import numpy as np
import pandas as pd
import pytest
from scipy.stats import randint

from dicer import ColumnTracker, FrameTracker
from dicer.domain import FixedPointColumn, FloatingPointColumn, IntegerColumn


def test_frame_mark_after_one_hot_conversion_returns_categorical_lineage():
    source = pd.DataFrame({
        'red': [1, 0, 0], 'green': [0, 1, 0], 'blue': [0, 0, 1],
        'value': [1., 2., 3.],
    })
    tracker = (FrameTracker.from_dataframe(source)
               .assume(['red', 'green', 'blue'], into='color').one_hot()
               .transform['color'].to_categorical())
    categorical_data = tracker.unpack('data').copy(deep=True)
    fit = tracker.mark('categorical').transform['color'].encode().finish()
    suffix = fit.transformation.from_mark('categorical')

    pd.testing.assert_frame_equal(fit.transformation.apply(source), fit.data)
    pd.testing.assert_frame_equal(suffix.apply(categorical_data), fit.data)
    assert suffix.input_domain['color'] == fit.transformation.transformations[0].transformation.output_domain
    np.testing.assert_array_equal(suffix['color'].inverse.apply(fit.data['color']), categorical_data['color'])
    assert suffix['value'].input_domain == suffix.input_domain['value']


def test_frame_marks_capture_the_entire_intermediate_frame_and_derived_columns():
    source = pd.DataFrame({'x': [1., 2.], 'z': [3., 4.]})
    tracker = FrameTracker.from_dataframe(source).transform['x'].affine(2., 0.)
    middle_data = tracker.unpack('data').copy(deep=True)
    tracker = tracker.mark('middle')
    fit = (tracker.transform('x', into='derived').affine(3., 0.)
           .transform['z'].affine(4., 0.).mark('end').finish())
    suffix = fit.transformation.from_mark('middle')
    pd.testing.assert_frame_equal(suffix.apply(middle_data), fit.data)
    np.testing.assert_allclose(suffix['derived'](middle_data['x']), fit.data['derived'])
    assert suffix['derived'].input_domain == suffix.input_domain['x']
    end = fit.transformation.from_mark('end')
    pd.testing.assert_frame_equal(end.apply(fit.data), fit.data)
    assert end.input_domain == fit.transformation.output_domain
    pd.testing.assert_frame_equal(suffix.from_mark('end').apply(fit.data), fit.data)


def test_column_marks_follow_domain_restrictions_and_preserve_inverses():
    tracker = (ColumnTracker(IntegerColumn(), np.array([12, 23, 34]))
               .transform.to_fixed_point(2).mark('scaled').transform.to_int()
               .assume.ge(10).assume.le(40))
    fit = tracker.finish()
    suffix = fit.transformation.from_mark('scaled')
    assert fit.transformation.input_domain == IntegerColumn(10, 40)
    assert suffix.input_domain == FixedPointColumn(2, .1, .4)
    assert suffix.output_domain == IntegerColumn(10, 40)
    np.testing.assert_array_equal(suffix.apply([.12, .23, .34]), fit.data)
    np.testing.assert_allclose(suffix.inverse.apply(fit.data), [.12, .23, .34])
    pulled = suffix.pullback_distribution(randint(12, 15))
    np.testing.assert_allclose(pulled.pmf([.12, .13, .14]), 1 / 3)


def test_frame_marks_follow_domain_restrictions():
    source = pd.DataFrame({'x': [12, 23, 34]})
    tracker = (FrameTracker.from_dataframe(source).transform['x'].to_fixed_point(2)
               .mark('scaled').transform['x'].to_int()
               .assume['x'].ge(10).assume['x'].le(40))
    fit = tracker.finish()
    suffix = fit.transformation.from_mark('scaled')
    assert suffix.input_domain['x'] == FixedPointColumn(2, .1, .4)
    assert suffix.output_domain['x'] == IntegerColumn(10, 40)
    assert fit.transformation.input_domain['x'] == IntegerColumn(10, 40)
    pd.testing.assert_frame_equal(suffix.apply(pd.DataFrame({'x': [.12, .23, .34]})), fit.data)


def test_marks_at_start_and_end_and_multiple_marks():
    tracker = (ColumnTracker(FloatingPointColumn(0, 2), np.array([0., 1.]))
               .mark('start').transform.affine(2., 1.).mark('end').mark('also_end'))
    transform = tracker.finish().transformation
    np.testing.assert_allclose(transform.from_mark('start')([0., 1.]), [1., 3.])
    end = transform.from_mark('end')
    np.testing.assert_allclose(end([1., 3.]), [1., 3.])
    np.testing.assert_allclose(end.from_mark('also_end')([1., 3.]), [1., 3.])
    assert end.input_domain == transform.output_domain
    with pytest.raises(KeyError, match='Unknown pipeline mark'):
        transform.from_mark('missing')


def test_duplicate_mark_does_not_consume_frame_tracker():
    source = pd.DataFrame({'x': [1., 2.]})
    tracker = FrameTracker.from_dataframe(source).mark('here')
    with pytest.raises(ValueError, match='already exists'):
        tracker.mark('here')
    fit = tracker.transform['x'].affine(2., 0.).finish()
    pd.testing.assert_frame_equal(fit.transformation.from_mark('here').apply(source), fit.data)


def test_frame_mark_without_operations_survives_later_assumptions():
    source = pd.DataFrame({'x': [1., 2.]})
    fit = (FrameTracker.from_dataframe(source).mark('start')
           .assume['x'].ge(0.).finish())
    suffix = fit.transformation.from_mark('start')
    assert suffix.input_domain['x'].lb == 0.
    pd.testing.assert_frame_equal(suffix.apply(source), source)


def test_frame_mark_before_grouped_one_hot_assumption():
    source = pd.DataFrame({'red': [1, 0], 'blue': [0, 1]})
    tracker = (FrameTracker.from_dataframe(source).mark('start')
               .assume(['red', 'blue'], into='color').one_hot()
               .transform['color'].to_categorical())
    fit = tracker.finish()
    suffix = fit.transformation.from_mark('start')
    assert list(suffix.input_domain.column_names) == ['color']
    pd.testing.assert_frame_equal(suffix.apply(source), fit.data)


def test_frame_mark_uses_reconciled_boundary_for_sibling_branches():
    source = pd.DataFrame({'x': [12, 23, 34]})
    tracker = (FrameTracker.from_dataframe(source)
               .transform('x', into='a').to_fixed_point(2)
               .mark('after_a')
               .transform('x', into='b').to_fixed_point(1)
               .assume['a'].ge(.1).assume['a'].le(.4))
    fit = tracker.finish()
    suffix = fit.transformation.from_mark('after_a')
    assert suffix.input_domain['x'] == IntegerColumn(10, 40)
    assert suffix.input_domain['a'] == FixedPointColumn(2, .1, .4)
    assert suffix.output_domain['b'] == FixedPointColumn(1, 1, 4)
    boundary = pd.DataFrame({'x': [12, 23, 34], 'a': [.12, .23, .34]})
    pd.testing.assert_frame_equal(suffix.apply(boundary), fit.data)
