import numpy as np
import pandas as pd
import pytest
from scipy.stats import uniform

from dicer import ColumnTracker, FrameTracker
from dicer.domain import FixedPointColumn, FloatingPointColumn
from dicer.stats import Delta
from dicer.transform.continuous import FixedPointToFloating, RoundToFixedPoint


@pytest.mark.parametrize('digits,values', [(2, [.12, .34]), (0, [1., 2.]), (-1, [10., 20.])])
def test_to_floating_is_identity_with_rounding_inverse(digits, values):
    domain = FixedPointColumn(digits, min(values), max(values))
    fit = ColumnTracker(domain, np.array(values)).transform.to_floating().finish()
    t = fit.transformation
    assert isinstance(t, FixedPointToFloating)
    assert isinstance(t.inverse, RoundToFixedPoint)
    assert t.output_domain == FloatingPointColumn(domain.lb, domain.ub)
    assert t.inverse.output_domain == domain
    np.testing.assert_allclose(t(values), values)
    np.testing.assert_allclose(t.inverse(t(values)), values)
    np.testing.assert_allclose(fit.data, values)


def test_to_floating_preserves_distribution_and_inverse_rounds():
    domain = FixedPointColumn(1, 0, 1)
    t = domain.transform.to_floating().finish().transformation
    continuous = t.pushforward_distribution(uniform(0, 1))
    assert continuous.domain == FloatingPointColumn(0, 1)
    assert continuous.pdf(.25) == 1.
    assert continuous.pmf(.25) == 0.
    atom = t.pushforward_distribution(Delta(domain, .2))
    assert atom.domain == FloatingPointColumn(0, 1)
    assert atom.pmf(.2) == 1.
    reconstructed = t.pullback_distribution(uniform(0, 1))
    np.testing.assert_allclose(reconstructed.pmf([0., .1, .5, 1.]), [.05, .1, .1, .05])
    assert reconstructed.pdf(.5) == 0.


def test_fixed_point_floating_fallback_is_an_explicit_pipeline_step():
    domain = FixedPointColumn(1, 0, 1)
    t = domain.transform.affine(2., 1.).finish().transformation
    assert len(t.transformations) == 2
    assert isinstance(t.transformations[0], FixedPointToFloating)
    assert t.transformations[1].input_domain == FloatingPointColumn(0, 1)
    np.testing.assert_allclose(t([.1, .5]), [1.2, 2.])
    np.testing.assert_allclose(t.inverse([1.24, 2.]), [.1, .5])
    with pytest.raises(TypeError, match='fixed_point'):
        t.pullback_distribution(uniform(1., 2.), fixed_point=False)


def test_mark_after_to_floating_exposes_continuous_reconstruction():
    domain = FixedPointColumn(1, 0, 1)
    fit = (ColumnTracker(domain, np.array([.1, .2, .3]))
           .transform.to_floating().mark('continuous')
           .transform.digitize([.27]).finish())
    t = fit.transformation
    suffix = t.from_mark('continuous')
    assert suffix.input_domain == FloatingPointColumn(0, 1)
    assert suffix.inverse.conditional(0).pdf(.1) == pytest.approx(1 / .27)
    assert t.inverse.conditional(0).pmf(.3) == pytest.approx(.02 / .27)


def test_nullable_frame_to_floating_and_floating_fallback():
    source = pd.DataFrame({'x': [.1, np.nan, .3]})
    tracker = FrameTracker.from_dataframe(source).assume['x'].fixed_point(1)
    tracker = tracker.transform['x'].to_floating().mark('continuous')
    fit = tracker.transform['x'].affine(2., 0.).finish()
    assert isinstance(fit.transformation.input_domain['x'], FixedPointColumn)
    assert isinstance(fit.transformation.from_mark('continuous').input_domain['x'], FloatingPointColumn)
    assert fit.transformation.from_mark('continuous').input_domain['x'].is_nullable
    pd.testing.assert_frame_equal(fit.transformation(source), fit.data)
    restored = fit.transformation['x'].inverse(fit.data['x'].to_numpy())
    np.testing.assert_allclose(restored[[0, 2]], [.1, .3])
    assert np.isnan(restored[1])


def test_floating_fallback_allows_non_grid_clip_bound():
    domain = FixedPointColumn(1, 0, 1)
    t = domain.transform.clip(ub=.55).finish().transformation
    assert t.output_domain == FloatingPointColumn(0, .55)
    np.testing.assert_allclose(t([.3, .7]), [.3, .55])
    assert t.inverse is None


def test_to_floating_restricts_source_grid_bounds():
    fit = (ColumnTracker(FixedPointColumn(1), np.array([.2, .3]))
           .transform.to_floating().assume.ge(.1).assume.le(.4).finish())
    assert fit.transformation.input_domain == FixedPointColumn(1, .1, .4)
    assert fit.transformation.output_domain == FloatingPointColumn(.1, .4)


def test_floating_restriction_between_grid_values_keeps_source_bounds():
    fit = (ColumnTracker(FixedPointColumn(1, 0, 1), np.array([.3, .4]))
           .transform.to_floating().assume.ge(.25).assume.le(.45).finish())
    t = fit.transformation
    assert t.input_domain == FixedPointColumn(1, .3, .4)
    assert t.output_domain == FloatingPointColumn(.3, .4)
    assert t.inverse(.3) == .3
    law = t.pullback_distribution(uniform(.3, .1))
    np.testing.assert_allclose(law.pmf([.3, .4]), [.5, .5])
    np.testing.assert_allclose(law.cdf([.2, .3, .4]), [0., .5, 1.])


def test_to_floating_preserves_nullable_float_dtype():
    source = pd.DataFrame({'x': pd.array([.1, None, .3], dtype='Float32')})
    fit = (FrameTracker.from_dataframe(source).assume['x'].fixed_point(1)
           .transform['x'].to_floating().finish())
    assert fit.data['x'].dtype == pd.Float32Dtype()
    assert fit.transformation.output_domain['x'].dtype == pd.Float32Dtype()
    pd.testing.assert_frame_equal(fit.transformation(source), fit.data)


def test_frame_mark_after_conversion_tracks_later_floating_bounds():
    source = pd.DataFrame({'x': [.3, .4]})
    fit = (FrameTracker.from_dataframe(source).assume['x'].fixed_point(1)
           .transform['x'].to_floating().mark('continuous')
           .assume['x'].ge(.25).assume['x'].le(.45).finish())
    suffix = fit.transformation.from_mark('continuous')
    assert fit.transformation.input_domain['x'] == FixedPointColumn(1, .3, .4, nullable=True)
    assert suffix.input_domain['x'] == FloatingPointColumn(.3, .4, nullable=True)
    pd.testing.assert_frame_equal(suffix.apply(source), fit.data)


def test_to_floating_keeps_float_aliases_and_atomic_probability_unchanged():
    domain = FixedPointColumn(1, 0, 1)
    t = domain.transform.to_floating().finish().transformation
    recorded = .1 + .2
    assert recorded != .3
    assert t(recorded) == recorded
    law = t.pushforward_distribution(Delta(domain, recorded))
    assert law.pmf(recorded) == 1.
    assert law.pmf(.3) == 0.
    assert t.inverse(recorded) == .3


def test_floating_and_fixed_point_inference_use_their_own_atom_semantics():
    alias = np.nextafter(.3, 1.)
    values = np.r_[np.full(30, .3), np.full(30, alias), np.arange(11) / 10]
    options = dict(num_bins=8, interior_atoms=[.3], left_tail=None, right_tail=None)
    fixed = FixedPointColumn(1, 0, 1).infer.quantile_discretize(data=values, **options).finish().transformation
    floating = FloatingPointColumn(0, 1).infer.quantile_discretize(data=values, **options).finish().transformation
    assert fixed(.3) == fixed(alias)
    assert floating(.3) != floating(alias)


def test_runtime_option_is_rejected_even_for_a_mark_only_pipeline():
    transform = ColumnTracker(FixedPointColumn(1, 0, 1)).mark('start').finish().transformation
    with pytest.raises(TypeError, match='fixed_point'):
        transform.inverse(0.2, fixed_point=False)


def test_to_floating_forwards_distribution_methods_and_original_support():
    domain = FixedPointColumn(1, 0, 2)
    t = domain.transform.to_floating().finish().transformation
    law = t.pushforward_distribution(uniform(1., 1.))
    assert law.domain == FloatingPointColumn(0, 2)
    np.testing.assert_allclose(law.support(), [1., 2.])
    assert law.mean() == pytest.approx(1.5)
    assert law.var() == pytest.approx(1 / 12)
    assert law.moment(2) == pytest.approx(7 / 3)
    assert law.expect(lambda x: x) == pytest.approx(1.5)
    clip = FloatingPointColumn(0, 2).transform.clip(ub=1., right_dist=law).finish().transformation
    assert clip.inverse.conditional(1.).mean() == pytest.approx(1.5)


def test_tracker_uses_grid_aligned_domain_after_float_assumptions():
    tracker = (ColumnTracker(FixedPointColumn(1, 0, 1), np.array([.3, .4]))
               .transform.to_floating().mark('continuous').assume.ge(.25).assume.le(.45))
    assert tracker.unpack('domain') == FloatingPointColumn(.3, .4)
    assert tracker.transformations.output_domain == tracker.unpack('domain')
    fit = tracker.transform.digitize([.35]).finish()
    suffix = fit.transformation.from_mark('continuous')
    assert suffix.input_domain == FloatingPointColumn(.3, .4)
    np.testing.assert_array_equal(suffix([.3, .4]), fit.data)


def test_series_restriction_reconciles_conversion_boundaries():
    conversion = FixedPointColumn(1, 0, 1).transform.to_floating().finish().transformation
    transform = conversion * conversion.inverse * conversion
    restricted = transform.restrict_output_domain(FloatingPointColumn(.25, .45))
    assert restricted.input_domain == FixedPointColumn(1, .3, .4)
    assert restricted.output_domain == FloatingPointColumn(.3, .4)
    steps = restricted.transformations
    assert all(left.output_domain == right.input_domain for left, right in zip(steps, steps[1:]))
    np.testing.assert_allclose(restricted([.3, .4]), [.3, .4])
