import numpy as np
import pandas as pd
import pytest

from dicer import Column, FrameTracker, NullableColumn
from dicer import domain as d
from dicer.tracking import ColumnTracker
from dicer.transform.missing import Impute, MissingIndicator


@pytest.mark.parametrize(
    'dtype, value_type',
    [
        (pd.Int64Dtype(), d.IntegerColumn),
        (pd.Float64Dtype(), d.FloatingPointColumn),
        (pd.BooleanDtype(), d.GenericColumn),
        (pd.StringDtype(), d.GenericColumn),
    ],
)
def test_pandas_nullable_dtypes_create_nullable_domains(dtype, value_type):
    column = Column.from_dtype(dtype)

    assert isinstance(column, NullableColumn)
    assert isinstance(column.value_domain, value_type)
    assert column.dtype == dtype
    assert column.missing_value is pd.NA


def test_numpy_dtypes_do_not_imply_nullability():
    assert isinstance(Column.from_dtype(np.float64), d.FloatingPointColumn)
    assert isinstance(Column.from_dtype(np.int64), d.IntegerColumn)
    assert not Column.from_dtype(np.float64).is_nullable


def test_float_series_with_nan_is_nullable_evidence():
    column = Column.from_series(pd.Series([1.0, np.nan]))

    assert isinstance(column, NullableColumn)
    assert np.isnan(column.missing_value)
    assert isinstance(column.value_domain, d.FloatingPointColumn)


def test_non_float_series_does_not_infer_sentinel():
    column = Column.from_series(pd.Series(['ok', 'N/A'], dtype=object))

    assert isinstance(column, d.GenericColumn)
    assert not column.is_nullable


@pytest.mark.parametrize(
    'value_domain, missing_value',
    [
        (d.FloatingPointColumn(-1.0, 1.0), np.nan),
        (d.FixedPointColumn(2, 0.0, 1.0), np.nan),
        (d.IntegerColumn(0, 10), -1),
        (d.FiniteUnorderedColumn(['a', 'b']), 'N/A'),
    ],
)
def test_nullable_type_metadata_comes_from_value_domain(
    value_domain,
    missing_value,
):
    column = NullableColumn(value_domain, missing_value)

    assert column.ordered == value_domain.ordered
    assert column.is_ordered == value_domain.is_ordered
    assert column.is_continuous == getattr(
        value_domain,
        'is_continuous',
        False,
    )
    assert column.is_bounded == getattr(value_domain, 'is_bounded', False)
    assert column.is_bounded_left == getattr(
        value_domain,
        'is_bounded_left',
        False,
    )
    assert column.is_bounded_right == getattr(
        value_domain,
        'is_bounded_right',
        False,
    )
    if hasattr(value_domain, 'decimals'):
        assert column.decimals == value_domain.decimals
    else:
        assert not hasattr(column, 'decimals')


def test_categorical_dtype_implies_nullability():
    values = pd.Series(pd.Categorical(
        ['open', None, 'closed'],
        categories=['open', 'closed'],
    ))
    column = Column.from_series(values)
    assert isinstance(column, NullableColumn)
    assert isinstance(column.value_domain, d.PandasCategoricalColumn)
    assert np.isnan(column.missing_value)

    fit = (
        ColumnTracker.from_series(values)
        .infer.impute('mode')
        .finish()
    )

    assert fit.data.tolist() == ['open', 'open', 'closed']
    assert isinstance(fit.data, pd.Categorical)


def test_nullable_validation_masks_sentinel_before_value_validation():
    values = pd.Series([1, -1, 2], dtype=np.int64)
    tracker = (
        ColumnTracker.from_series(values)
        .assume.missing_value(-1)
        .assume.nonnegative()
    )
    column = tracker.unpack('domain')

    column.validate(pd.Series([-1, 0, 4]))
    with pytest.raises(ValueError, match='within'):
        column.validate(pd.Series([-2, -1, 4]))


def test_nullable_support_excludes_string_sentinel():
    values = pd.Series(['open', 'N/A', 'closed'], dtype=object)
    column = (
        ColumnTracker.from_series(values)
        .assume.missing_value('N/A')
        .assume.has_support(['open', 'closed'])
        .unpack('domain')
    )

    assert np.array_equal(column.value_domain.values, ['open', 'closed'])
    column.validate(values)
    with pytest.raises(ValueError, match='finite domain'):
        column.validate(pd.Series(['unknown', 'N/A']))


def test_different_missing_value_cannot_replace_existing_declaration():
    tracker = ColumnTracker.from_series(pd.Series([1, -1]))
    tracker = tracker.assume.missing_value(-1)

    with pytest.raises(ValueError, match='different missing value'):
        tracker.assume.missing_value(-2)


def test_null_like_markers_use_pandas_missing_semantics():
    left = NullableColumn(d.FloatingPointColumn(), np.nan)
    same = NullableColumn(d.FloatingPointColumn(), np.nan)
    pandas_na = NullableColumn(d.FloatingPointColumn(), pd.NA)

    assert left == same
    assert left == pandas_na
    left.validate(pd.Series([1.0, np.nan]))
    values = pd.Series([np.nan, pd.NA, None], dtype=object)
    assert left.is_missing(values).tolist() == [True, True, True]
    assert pandas_na.is_missing(values).tolist() == [True, True, True]


def test_finite_nullable_domain_enumerates_missing_last():
    column = NullableColumn(d.FiniteUnorderedColumn(['a', 'b']), 'N/A')

    assert column.cardinality == 3
    assert column.index(['b', 'N/A', 'unknown']).tolist() == [1, 2, -1]
    assert column.at([0, 2]).tolist() == ['a', 'N/A']
    assert column.values.tolist() == ['a', 'b', 'N/A']


def test_finite_value_domain_cannot_also_contain_missing_value():
    with pytest.raises(ValueError, match='must not also belong'):
        NullableColumn(d.FiniteUnorderedColumn(['a', 'N/A']), 'N/A')


def test_constant_imputation_removes_nullability():
    values = pd.Series([1, -1, 3], dtype=np.int64)
    fit = (
        ColumnTracker.from_series(values)
        .assume.missing_value(-1)
        .transform.impute(0)
        .finish()
    )

    assert np.array_equal(fit.data, [1, 0, 3])
    assert isinstance(fit.transformation, Impute)
    assert isinstance(fit.transformation.output_domain, d.IntegerColumn)


def test_pandas_nullable_dtype_is_preserved_by_imputation():
    train = pd.DataFrame({'count': pd.Series([1, pd.NA, 3], dtype='Int64')})
    fit = FrameTracker.from_dataframe(train).transform['count'].impute(0).finish()

    assert fit.data['count'].tolist() == [1, 0, 3]
    assert fit.data['count'].dtype == pd.Int64Dtype()
    assert fit.transformation.output_domain['count'].dtype == pd.Int64Dtype()
    fit.transformation.output_domain.validate(fit.data)


@pytest.mark.parametrize(
    'strategy, expected',
    [('mean', 3.0), ('median', 3.0), ('mode', 1.0)],
)
def test_fitted_float_imputation_strategies(strategy, expected):
    values = pd.Series([1.0, np.nan, 1.0, 5.0, 5.0])
    fit = ColumnTracker.from_series(values).infer.impute(strategy).finish()

    assert fit.transformation.fill_value == expected
    assert fit.data[1] == expected


def test_mode_imputation_tie_uses_first_observed_value():
    values = pd.Series(['b', 'N/A', 'a', 'a', 'b'], dtype=object)
    fit = (
        ColumnTracker.from_series(values)
        .assume.missing_value('N/A')
        .infer.impute('mode')
        .finish()
    )

    assert fit.transformation.fill_value == 'b'
    assert fit.data.tolist() == ['b', 'b', 'a', 'a', 'b']


def test_inferred_imputation_rejects_all_missing_values():
    values = pd.Series([np.nan, np.nan], dtype=np.float64)

    with pytest.raises(ValueError, match='all-missing'):
        ColumnTracker.from_series(values).infer.impute('median')


def test_mean_imputation_rejects_integer_value_domain():
    values = pd.Series([1, -1, 3], dtype=np.int64)
    tracker = ColumnTracker.from_series(values).assume.missing_value(-1)

    with pytest.raises(TypeError, match='floating-point'):
        tracker.infer.impute('mean')


def test_imputation_value_must_belong_to_value_domain():
    values = pd.Series([1, -1, 3], dtype=np.int64)
    tracker = (
        ColumnTracker.from_series(values)
        .assume.missing_value(-1)
        .assume.nonnegative()
    )

    with pytest.raises(ValueError, match='within'):
        tracker.transform.impute(-2)


def test_frame_replay_uses_frozen_sentinel_and_fill_value():
    train = pd.DataFrame({'value': [1.0, np.nan, 5.0]})
    fit = FrameTracker.from_dataframe(train).infer['value'].impute('median').finish()
    test = pd.DataFrame({'value': [np.nan, 9.0]})

    fit.transformation.validate(test)
    replayed = fit.transformation.apply(test)

    assert replayed['value'].tolist() == [3.0, 9.0]
    assert fit.transformation['value'].fill_value == 3.0


def test_assumption_after_imputation_restricts_nullable_input_domain():
    source = pd.DataFrame({'count': [2, -1, 4]})
    fit = (
        FrameTracker.from_dataframe(source)
        .assume['count'].missing_value(-1)
        .transform['count'].impute(0)
        .assume['count'].nonnegative()
        .finish()
    )

    input_column = fit.transformation.input_domain['count']
    assert isinstance(input_column, NullableColumn)
    assert input_column.value_domain.lb == 0
    fit.transformation.validate(source)


def test_missing_indicator_can_be_derived_before_imputation():
    source = pd.DataFrame({'count': [2, -1, 4]})
    fit = (
        FrameTracker.from_dataframe(source)
        .assume['count'].missing_value(-1)
        .transform('count', into='count_missing').missing_indicator()
        .transform['count'].impute(0)
        .finish()
    )

    assert fit.data.to_dict(orient='list') == {
        'count': [2, 0, 4],
        'count_missing': [0, 1, 0],
    }
    assert fit.data['count_missing'].dtype == np.dtype(np.uint8)
    assert isinstance(fit.transformation['count'], Impute)
    assert isinstance(fit.transformation['count_missing'], MissingIndicator)


def test_nullable_filter_selects_only_nullable_columns():
    source = pd.DataFrame({
        'nullable': [1.0, np.nan],
        'ordinary': [1.0, 2.0],
    })
    fit = (
        FrameTracker.from_dataframe(source)
        .transform(nullable=True).impute(0.0)
        .finish()
    )

    assert not fit.transformation.output_domain['nullable'].is_nullable
    assert not fit.transformation.output_domain['ordinary'].is_nullable
    assert fit.data['nullable'].tolist() == [1.0, 0.0]


def test_imputation_distribution_pullback_is_explicitly_unsupported():
    transformation = Impute(
        NullableColumn(d.FloatingPointColumn(), np.nan),
        0.0,
    )

    with pytest.raises(NotImplementedError, match='pullback'):
        transformation.pullback_distribution(object())
