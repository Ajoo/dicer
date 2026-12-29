import numpy as np
import pandas as pd
import pytest

from dicer import Column, FrameTracker
from dicer import domain as d
from dicer.missing import propagate_missing, with_missing
from dicer.stats import Delta
from dicer.tracking import ColumnTracker
from dicer.transform.missing import (
    FillMissing,
    MissingAwareTransformation,
    MissingIndicator,
    ToNativeMissing,
)


@pytest.mark.parametrize(
    'dtype, column_type',
    [
        (np.dtype(np.float64), d.FloatingPointColumn),
        (pd.Int64Dtype(), d.IntegerColumn),
        (pd.Float64Dtype(), d.FloatingPointColumn),
        (pd.BooleanDtype(), d.GenericColumn),
        (pd.StringDtype(), d.GenericColumn),
    ],
)
def test_native_missing_dtypes_are_nullable_by_default(
    dtype,
    column_type,
):
    column = Column.from_dtype(dtype)

    assert isinstance(column, column_type)
    assert column.is_nullable
    assert column.dtype == dtype
    assert column.missing_value is d._NATIVE_MISSING


def test_numpy_integer_and_object_dtypes_are_not_natively_nullable():
    integer = Column.from_dtype(np.dtype(np.int64))
    objects = Column.from_dtype(np.dtype(object))

    assert isinstance(integer, d.IntegerColumn)
    assert not integer.is_nullable
    assert isinstance(objects, d.GenericColumn)
    assert not objects.is_nullable


def test_float_series_is_nullable_even_without_nan():
    with_nan = Column.from_series(pd.Series([1.0, np.nan]))
    without_nan = Column.from_series(pd.Series([1.0, 2.0]))

    assert isinstance(with_nan, d.FloatingPointColumn)
    assert isinstance(without_nan, d.FloatingPointColumn)
    assert with_nan.is_nullable
    assert without_nan.is_nullable


def test_categorical_dtype_is_directly_nullable():
    dtype = pd.CategoricalDtype(['open', 'closed'])
    column = Column.from_dtype(dtype)

    assert isinstance(column, d.PandasCategoricalColumn)
    assert column.is_nullable
    assert column.dtype == dtype
    assert column.missing_value is d._NATIVE_MISSING


def test_native_nullable_validation_masks_missing_values():
    column = Column.from_dtype(pd.Int64Dtype()).with_new_bounds(
        lower_bound=0,
    )
    values = pd.Series([0, pd.NA, 4], dtype='Int64')

    assert column.missing_mask(values).tolist() == [False, True, False]
    assert column.observed_values(values).tolist() == [0, 4]
    column.validate(values)
    with pytest.raises(ValueError, match='within'):
        column.validate(pd.Series([-1, pd.NA, 4], dtype='Int64'))

    nonnullable = column.observed
    with pytest.raises(ValueError, match='Missing values'):
        nonnullable.validate(pd.Series([0, pd.NA], dtype='Int64'))


def test_scalar_column_validation():
    d.IntegerColumn(0, 2).validate(1)
    d.FiniteUnorderedColumn(['a', 'b']).validate('a')
    d.PandasCategoricalColumn(
        pd.CategoricalDtype(['a', 'b']),
    ).validate('a')
    Column.from_dtype(pd.Int64Dtype()).validate(pd.NA)

    with pytest.raises(ValueError, match='within'):
        d.IntegerColumn(0, 2).validate(3)
    with pytest.raises(ValueError, match='finite domain'):
        d.FiniteUnorderedColumn(['a', 'b']).validate('c')


def test_infer_missing_sets_native_nullable_flag_from_data():
    absent = ColumnTracker.from_series(
        pd.Series([1.0, 2.0])
    ).infer.missing()
    present = ColumnTracker.from_series(
        pd.Series([1.0, np.nan])
    ).infer.missing()

    assert not absent.is_nullable
    assert present.is_nullable


def test_native_missing_capability_is_derived_from_the_domain_type():
    column = d.FloatingPointColumn(nullable=False)

    assert not column.is_nullable
    nullable = with_missing(column)
    assert nullable.missing_mask([1.0, np.nan]).tolist() == [False, True]
    assert nullable.is_nullable


def test_assume_missing_without_value_enables_native_nullability():
    tracker = (
        ColumnTracker.from_series(pd.Series([1.0, 2.0]))
        .infer.missing()
    )

    assert not tracker.is_nullable
    assert tracker.assume.missing().is_nullable


def test_assume_missing_without_value_requires_native_representation():
    tracker = ColumnTracker.from_series(
        pd.Series([1, 2], dtype=np.int64)
    )

    with pytest.raises(TypeError, match='requires an explicit missing value'):
        tracker.assume.missing()


def test_none_remains_a_valid_explicit_missing_value():
    values = pd.Series(['open', None, 'closed'], dtype=object)
    domain = (
        ColumnTracker.from_series(values)
        .assume.missing(None)
        .unpack('domain')
    )

    assert isinstance(domain, d.GenericColumn)
    assert domain.missing_value is None

    output = propagate_missing(domain, d.GenericColumn(object))
    assert isinstance(output, d.GenericColumn)
    assert output.missing_value is None


def test_explicit_none_does_not_match_other_pandas_missing_values():
    column = with_missing(d.GenericColumn(object), None)

    assert column.missing_mask(
        np.asarray([None, np.nan, pd.NA, 'open'], dtype=object)
    ).tolist() == [True, False, False, False]


def test_infer_missing_unwraps_unused_explicit_sentinel():
    tracker = (
        ColumnTracker.from_series(pd.Series([1, 2], dtype=np.int64))
        .assume.missing(-1)
        .infer.missing()
    )

    assert isinstance(tracker.unpack('domain'), d.IntegerColumn)
    assert not tracker.is_nullable


def test_native_nullable_float_transform_preserves_nan():
    values = pd.Series([1.0, np.nan, 3.0])
    fit = ColumnTracker.from_series(values).transform.affine(2.0, 1.0).finish()

    assert isinstance(fit.transformation, MissingAwareTransformation)
    assert fit.transformation.output_domain.is_nullable
    assert fit.data[0] == 3.0
    assert np.isnan(fit.data[1])
    assert fit.data[2] == 7.0


def test_nullable_transform_conditionals_are_for_observed_values():
    transformation = (
        ColumnTracker.from_series(pd.Series([1.0, np.nan, 3.0]))
        .transform.affine(2.0, 1.0)
        .finish()
        .transformation
    )

    conditional = transformation.conditional(1.0)
    assert not conditional.domain.is_nullable
    assert conditional.value == 3.0

    with pytest.raises(ValueError, match='observed input value'):
        transformation.conditional(np.nan)


def test_frequency_encode_ignores_and_preserves_primary_missing_values():
    values = np.array([0, -1, 0, 1])
    fit = (
        ColumnTracker(d.UnorderedIntegerColumn(2), data=values)
        .assume.missing(-1)
        .infer.frequency_encode()
        .finish()
    )

    np.testing.assert_allclose(fit.data[[0, 2, 3]], [2 / 3, 2 / 3, 1 / 3])
    assert pd.isna(fit.data[1])
    assert fit.transformation.input_domain.cardinality == 2


def test_null_preserving_transform_accepts_an_all_missing_batch():
    values = pd.Series([np.nan, np.nan], dtype=np.float64)
    fit = ColumnTracker.from_series(values).transform.affine(2.0, 1.0).finish()

    assert np.all(np.isnan(fit.data))


def test_pandas_nullable_integer_transform_preserves_pd_na():
    values = pd.Series([1, pd.NA, 3], dtype='Int64')
    fit = ColumnTracker.from_series(values).transform.affine(1, 1).finish()

    assert fit.data.tolist() == [2, pd.NA, 4]
    assert fit.data.dtype == pd.Int64Dtype()
    assert fit.transformation.output_domain.is_nullable


def test_nullable_categorical_encode_preserves_missing_as_nullable_code():
    values = pd.Series(pd.Categorical(
        ['open', None, 'closed'],
        categories=['open', 'closed'],
    ))
    fit = ColumnTracker.from_series(values).transform.encode().finish()

    assert fit.data.tolist() == [0, pd.NA, 1]
    assert fit.data.dtype == pd.Int64Dtype()
    assert isinstance(fit.transformation.output_domain, d.UnorderedIntegerColumn)
    assert fit.transformation.output_domain.is_nullable


def test_native_nullable_inference_uses_only_observed_values():
    values = pd.Series([2.0, np.nan, 5.0])
    inferred = ColumnTracker.from_series(values).infer.lb()

    assert inferred.lb == 2.0
    assert inferred.is_nullable

    fit = inferred.infer.standardize().finish()
    assert np.isnan(fit.data[1])


def test_fitted_transform_ignores_missing_and_preserves_it_in_output():
    values = pd.Series(pd.Categorical(
        ['a', None, 'a', 'b'],
        categories=['a', 'b'],
    ))
    fit = (
        ColumnTracker.from_series(values)
        .transform.encode()
        .infer.frequency_encode()
        .finish()
    )

    np.testing.assert_allclose(
        fit.data[[0, 2, 3]],
        [2 / 3, 2 / 3, 1 / 3],
    )
    assert np.isnan(fit.data[1])
    assert fit.transformation.output_domain.is_nullable


def test_structured_transform_requires_nonnullable_input():
    values = pd.Series(pd.Categorical(
        ['open', 'closed'],
        categories=['open', 'closed'],
    ))
    tracker = ColumnTracker.from_series(values)

    with pytest.raises(NotImplementedError, match='structured output'):
        tracker.transform.one_hot_encode()

    fit = tracker.infer.missing().transform.one_hot_encode().finish()
    assert fit.data.shape == (2, 2)


def test_assume_missing_wraps_only_non_native_column_types():
    values = pd.Series([1, -1, 2], dtype=np.int64)
    tracker = ColumnTracker.from_series(values).assume.missing(-1)

    assert isinstance(tracker.unpack('domain'), d.IntegerColumn)
    assert tracker.missing_value == -1

    native = ColumnTracker.from_series(pd.Series([1.0, 2.0]))
    with pytest.raises(ValueError, match='native missing representation'):
        native.assume.missing(-1.0)


def test_assume_explicit_missing_value():
    values = pd.Series([1, -1, 2], dtype=np.int64)
    column = (
        ColumnTracker.from_series(values)
        .assume.missing(-1)
        .unpack('domain')
    )

    assert isinstance(column, d.IntegerColumn)
    assert column.missing_value == -1


def test_explicit_sentinel_assumptions_apply_to_observed_values():
    values = pd.Series([1, -1, 2], dtype=np.int64)
    column = (
        ColumnTracker.from_series(values)
        .assume.missing(-1)
        .assume.nonnegative()
        .unpack('domain')
    )

    column.validate(pd.Series([-1, 0, 4]))
    with pytest.raises(ValueError, match='within'):
        column.validate(pd.Series([-2, -1, 4]))


def test_explicit_sentinel_transform_normalizes_to_native_output_missing():
    values = pd.Series([1, -1, 3], dtype=np.int64)
    fit = (
        ColumnTracker.from_series(values)
        .assume.missing(-1)
        .transform.affine(1, 1)
        .finish()
    )

    assert fit.data.tolist() == [2, pd.NA, 4]
    assert fit.data.dtype == pd.Int64Dtype()
    assert fit.transformation.output_domain.is_nullable
    assert isinstance(fit.transformation.output_domain, d.IntegerColumn)


def test_transform_preserves_sentinel_when_output_has_no_native_missing():
    values = np.asarray(['a', 'N/A', 'b'], dtype=object)
    fit = (
        ColumnTracker(
            d.FiniteUnorderedColumn(['a', 'N/A', 'b']),
            data=values,
        )
        .assume.missing('N/A')
        .transform.map(
            [1, 2],
            d.FiniteOrderedColumn([1, 2]),
        )
        .finish()
    )

    assert fit.data.tolist() == [1, 'N/A', 2]
    assert fit.transformation.output_domain.missing_value == 'N/A'


def test_explicit_sentinel_inference_uses_only_observed_values():
    values = pd.Series([2, -1, 5], dtype=np.int64)
    tracker = ColumnTracker.from_series(values).assume.missing(-1)

    inferred = tracker.infer.lb()
    assert inferred.lb == 2

    fit = tracker.infer.quantile_discretize(2).finish()
    assert fit.data.tolist() == [0, pd.NA, 1]


def test_finite_sentinel_is_removed_from_value_support():
    values = np.asarray(['open', 'N/A', 'closed'], dtype=object)
    column = (
        ColumnTracker(
            d.FiniteUnorderedColumn(['open', 'N/A', 'closed']),
            data=values,
        )
        .assume.missing('N/A')
        .unpack('domain')
    )

    assert column.values.tolist() == ['open', 'closed']
    column.validate(values)


def test_explicit_nullable_domain_delegates_value_metadata():
    value_domain = d.IntegerColumn(0, 10)
    column = with_missing(value_domain, -1)

    assert isinstance(column, d.IntegerColumn)
    assert column.ordered == value_domain.ordered
    assert column.is_continuous == value_domain.is_continuous
    assert column.is_bounded == value_domain.is_bounded
    assert column.decimals == value_domain.decimals


def test_missing_marker_is_part_of_domain_equality():
    assert with_missing(d.IntegerColumn(), -1) != with_missing(
        d.IntegerColumn(),
        -2,
    )


def test_finite_explicit_nullable_domain_excludes_missing_from_support():
    column = with_missing(d.FiniteUnorderedColumn(['a', 'b']), 'N/A')

    assert column.cardinality == 2
    assert column.index(['b', 'N/A', 'unknown']).tolist() == [1, -1, -1]
    assert column.at([0, 1]).tolist() == ['a', 'b']
    assert column.values.tolist() == ['a', 'b']


def test_finite_integer_boundary_missing_value_restricts_observed_support():
    column = with_missing(d.IntegerColumn(-1, 2), -1)

    assert column.lb == 0
    assert column.cardinality == 3


def test_finite_integer_interior_missing_value_is_not_representable():
    with pytest.raises(ValueError, match='non-contiguous'):
        with_missing(d.IntegerColumn(0, 2), 1)


def test_missing_can_be_assumed_before_observed_integer_bounds():
    values = np.asarray([-1, 0, 2])
    tracker = (
        ColumnTracker(d.IntegerColumn(-1, 2), data=values)
        .assume.missing(-1)
        .assume.nonnegative()
    )

    assert tracker.lb == 0
    tracker.unpack('domain').validate(values)


@pytest.mark.parametrize(
    'domain, value',
    [
        (d.IntegerColumn(0, 2), 1),
        (d.FiniteOrderedColumn([1.0, 2.0]), 1.0),
        (d.FiniteUnorderedColumn(['a', 'b']), 'a'),
        (
            d.PandasCategoricalColumn(pd.CategoricalDtype(['a', 'b'])),
            'a',
        ),
        (d.UnorderedIntegerColumn(3), 1),
        (with_missing(d.FiniteUnorderedColumn(['a', 'b']), 'N/A'), 'N/A'),
    ],
)
def test_finite_domain_index_returns_int_for_scalar(domain, value):
    assert type(domain.index(value)) is int


def test_finite_value_domain_removes_the_declared_missing_value():
    column = with_missing(
        d.FiniteUnorderedColumn(['a', 'N/A']),
        'N/A',
    )

    assert column.values.tolist() == ['a']
    assert column.missing_value == 'N/A'


def test_categorical_value_can_be_transformed_to_native_missing():
    dtype = pd.CategoricalDtype(['open', 'closed', 'N/A'])
    values = pd.Series(pd.Categorical(
        ['open', 'N/A', None, 'closed'],
        dtype=dtype,
    ))
    fit = (
        ColumnTracker.from_series(values)
        .transform.to_native_missing('N/A')
        .finish()
    )

    assert isinstance(fit.transformation, MissingAwareTransformation)
    assert isinstance(fit.transformation.transformation, ToNativeMissing)
    assert isinstance(
        fit.transformation.output_domain,
        d.PandasCategoricalColumn,
    )
    assert fit.transformation.output_domain.values.tolist() == ['open', 'closed']
    assert fit.data.categories.tolist() == ['open', 'closed']
    assert fit.data[0] == 'open'
    assert pd.isna(fit.data[1])
    assert pd.isna(fit.data[2])
    assert fit.data[3] == 'closed'


def test_fill_missing_removes_explicit_nullability():
    values = pd.Series([1, -1, 3], dtype=np.int64)
    fit = (
        ColumnTracker.from_series(values)
        .assume.missing(-1)
        .transform.fill_missing(0)
        .finish()
    )

    assert np.array_equal(fit.data, [1, 0, 3])
    assert isinstance(fit.transformation, FillMissing)
    assert not fit.transformation.output_domain.is_nullable


def test_native_fill_missing_preserves_pandas_dtype_and_removes_nullability():
    train = pd.DataFrame({'count': pd.Series([1, pd.NA, 3], dtype='Int64')})
    fit = (
        FrameTracker.from_dataframe(train)
        .transform['count'].fill_missing(0)
        .finish()
    )

    assert fit.data['count'].tolist() == [1, 0, 3]
    assert fit.data['count'].dtype == pd.Int64Dtype()
    output = fit.transformation.output_domain['count']
    assert output.dtype == pd.Int64Dtype()
    assert not output.is_nullable


def test_fill_missing_extends_integer_domain():
    values = pd.Series([0, pd.NA, 2], dtype='Int64')
    fit = (
        ColumnTracker.from_series(values)
        .assume.nonnegative()
        .transform.fill_missing(-1)
        .finish()
    )

    assert fit.data.tolist() == [0, -1, 2]
    assert fit.data.dtype == pd.Int64Dtype()
    assert fit.transformation.output_domain.lb == -1
    assert not fit.transformation.output_domain.is_nullable


def test_domains_extend_their_own_support_with_value():
    integer = d.IntegerColumn(0, 2).with_value(-1)
    finite = d.FiniteUnorderedColumn(['a', 'b']).with_value('unknown')
    categorical = d.PandasCategoricalColumn(
        pd.CategoricalDtype(['a', 'b']),
        nullable=False,
    ).with_value('unknown')

    assert (integer.lb, integer.ub) == (-1, 2)
    assert finite.values.tolist() == ['a', 'b', 'unknown']
    assert categorical.values.tolist() == ['a', 'b', 'unknown']


def test_fill_missing_promotes_integer_storage_for_extended_bound():
    values = np.asarray([1, 255, 3], dtype=np.uint8)
    fit = (
        ColumnTracker.from_series(values)
        .assume.missing(255)
        .transform.fill_missing(-1)
        .finish()
    )

    assert fit.data.tolist() == [1, -1, 3]
    assert fit.data.dtype == np.dtype(np.int16)
    assert fit.transformation.output_domain.lb == -1


def test_fill_missing_extends_pandas_categorical_support():
    values = pd.Series(pd.Categorical(
        ['open', None, 'closed'],
        categories=['open', 'closed'],
    ))
    fit = ColumnTracker.from_series(values).transform.fill_missing('unknown').finish()

    assert fit.data.tolist() == ['open', 'unknown', 'closed']
    assert fit.data.categories.tolist() == ['open', 'closed', 'unknown']
    assert fit.transformation.output_domain.values.tolist() == [
        'open',
        'closed',
        'unknown',
    ]


@pytest.mark.parametrize(
    'strategy, expected',
    [('mean', 3.0), ('median', 3.0), ('mode', 1.0)],
)
def test_fitted_float_imputation_strategies(strategy, expected):
    values = pd.Series([1.0, np.nan, 1.0, 5.0, 5.0])
    fit = ColumnTracker.from_series(values).infer.impute(strategy).finish()

    assert fit.transformation.fill_value == expected
    assert fit.data[1] == expected
    assert not fit.transformation.output_domain.is_nullable


def test_inferred_imputation_rejects_all_missing_values():
    values = pd.Series([np.nan, np.nan], dtype=np.float64)

    with pytest.raises(ValueError, match='all-missing'):
        ColumnTracker.from_series(values).infer.impute('median')


def test_mode_imputation_tie_uses_first_observed_value():
    values = pd.Series(['b', 'N/A', 'a', 'a', 'b'], dtype=object)
    fit = (
        ColumnTracker.from_series(values)
        .assume.missing('N/A')
        .infer.impute('mode')
        .finish()
    )

    assert fit.transformation.fill_value == 'b'
    assert fit.data.tolist() == ['b', 'b', 'a', 'a', 'b']


def test_mean_imputation_rejects_integer_value_domain():
    tracker = (
        ColumnTracker.from_series(pd.Series([1, -1, 3], dtype=np.int64))
        .assume.missing(-1)
    )

    with pytest.raises(TypeError, match='floating-point'):
        tracker.infer.impute('mean')


def test_fill_missing_extends_explicit_sentinel_domain():
    fit = (
        ColumnTracker.from_series(pd.Series([1, -1, 3], dtype=np.int64))
        .assume.missing(-1)
        .assume.nonnegative()
        .transform.fill_missing(-2)
        .finish()
    )

    assert fit.data.tolist() == [1, -2, 3]
    assert fit.transformation.output_domain.lb == -2


def test_frame_replay_uses_fitted_native_imputation_value():
    train = pd.DataFrame({'value': [1.0, np.nan, 5.0]})
    fit = FrameTracker.from_dataframe(train).infer['value'].impute('median').finish()
    holdout = pd.DataFrame({'value': [np.nan, 9.0]})

    fit.transformation.validate(holdout)
    replayed = fit.transformation.apply(holdout)

    assert replayed['value'].tolist() == [3.0, 9.0]
    assert fit.transformation['value'].fill_value == 3.0


def test_assumption_after_fill_missing_restricts_nullable_input_domain():
    source = pd.DataFrame({'count': [2, -1, 4]})
    fit = (
        FrameTracker.from_dataframe(source)
        .assume['count'].missing(-1)
        .transform['count'].fill_missing(0)
        .assume['count'].nonnegative()
        .finish()
    )

    input_column = fit.transformation.input_domain['count']
    assert isinstance(input_column, d.IntegerColumn)
    assert input_column.lb == 0
    fit.transformation.validate(source)


def test_missing_indicator_can_be_derived_before_fill_missing():
    source = pd.DataFrame({'count': [2, -1, 4]})
    fit = (
        FrameTracker.from_dataframe(source)
        .assume['count'].missing(-1)
        .transform('count', into='count_missing').missing_indicator()
        .transform['count'].fill_missing(0)
        .finish()
    )

    assert fit.data.to_dict(orient='list') == {
        'count': [2, 0, 4],
        'count_missing': [0, 1, 0],
    }
    assert isinstance(fit.transformation['count'], FillMissing)
    assert isinstance(fit.transformation['count_missing'], MissingIndicator)


def test_nullable_filter_uses_domain_flag_not_observed_null_count():
    source = pd.DataFrame({
        'with_nan': [1.0, np.nan],
        'without_nan': [1.0, 2.0],
    })
    fit = (
        FrameTracker.from_dataframe(source)
        .transform(nullable=True).fill_missing(0.0)
        .finish()
    )

    assert not fit.transformation.output_domain['with_nan'].is_nullable
    assert not fit.transformation.output_domain['without_nan'].is_nullable
    assert fit.data['with_nan'].tolist() == [1.0, 0.0]


def test_fill_missing_distribution_transport_is_identity_on_observed_values():
    transformation = FillMissing(
        with_missing(d.IntegerColumn(), -1),
        0,
    )
    distribution = Delta(d.IntegerColumn(), 2)

    assert transformation.pushforward_distribution(distribution) is distribution
    assert transformation.pullback_distribution(distribution) is distribution

    inverse = transformation.inverse
    assert inverse is not None
    assert inverse.inverse is transformation
    assert inverse.output_domain == transformation.input_domain
    np.testing.assert_array_equal(inverse([0, 2]), [0, 2])
    assert inverse.conditional(0).pmf(0) == 1
    assert inverse.pushforward_distribution(distribution) is distribution


def test_categorical_fill_inverse_returns_observed_values():
    input_domain = d.PandasCategoricalColumn(pd.CategoricalDtype(['a', 'b']))
    transformation = FillMissing(input_domain, 'a')
    values = pd.Categorical(['a', 'b'], dtype=input_domain.dtype)
    inverse = transformation.inverse
    assert inverse is not None
    assert inverse.output_domain == input_domain
    assert inverse(values) is values
    assert inverse.conditional('a').pmf('a') == 1


@pytest.mark.parametrize('categorical', [False, True])
def test_fill_missing_extending_observed_domain_has_no_inverse_or_pullback(categorical):
    if categorical:
        input_domain = d.PandasCategoricalColumn(pd.CategoricalDtype(['a', 'b']))
        fill_value = 'unknown'
        distribution = Delta(input_domain.observed, 'a')
    else:
        input_domain = with_missing(d.IntegerColumn(1, 3), -1)
        fill_value = 0
        distribution = Delta(input_domain.observed, 2)

    transformation = FillMissing(input_domain, fill_value)
    assert transformation.inverse is None
    assert transformation.pushforward_distribution(distribution) is distribution
    with pytest.raises(NotImplementedError, match='extends the observed input domain'):
        transformation.pullback_distribution(distribution)


def test_fill_missing_with_in_domain_value_composes_an_inverse():
    input_domain = with_missing(d.IntegerColumn(0, 4), -1)
    fit = (ColumnTracker(input_domain, np.array([0, -1, 4]))
           .transform.fill_missing(2).transform.digitize([2]).finish())
    transformation = fit.transformation
    inverse = transformation.inverse
    assert inverse is not None
    assert inverse.output_domain == input_domain
    codes = np.array([0, 1, 1, 0])
    values = inverse(codes, random_state=0)
    np.testing.assert_array_equal(transformation(values), codes)
    assert inverse.conditional(0).pmf(0) == pytest.approx(.5)


def test_restricting_fill_missing_keeps_original_observed_bounds():
    original = FillMissing(with_missing(d.IntegerColumn(1, 3), -10), -2)
    restricted = original.restrict_output_domain(d.IntegerColumn(-2, 2))
    assert restricted.input_domain.observed == d.IntegerColumn(1, 2)
    assert restricted.output_domain == d.IntegerColumn(-2, 2)
    assert restricted.inverse is None
    with pytest.raises(NotImplementedError, match='extends the observed input domain'):
        restricted.pullback_distribution(Delta(d.IntegerColumn(-2, 2), 1))


def test_restricting_fill_missing_keeps_original_categories():
    original = FillMissing(d.PandasCategoricalColumn(pd.CategoricalDtype(['a', 'b'])), 'unknown')
    restricted = original.restrict_output_domain(
        d.PandasCategoricalColumn(pd.CategoricalDtype(['a', 'unknown']), nullable=False)
    )
    assert restricted.input_domain.values.tolist() == ['a']
    assert restricted.output_domain.values.tolist() == ['a', 'unknown']
    assert restricted.inverse is None
