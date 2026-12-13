import numpy as np
import pandas as pd
import pytest
from scipy.stats import randint

from dicer.domain import FixedPointColumn, FloatingPointColumn, IntegerColumn
from dicer.stats import Delta
from dicer.tracking import ColumnTracker


@pytest.mark.parametrize('digits, values, expected', [
    (1, [.26, .34, .36], [.3, .3, .4]),
    (0, [-1.5, .5, 1.5], [-2., 0., 2.]),
    (-1, [12., 25., 28.], [10., 20., 30.]),
])
def test_snap_to_grid_and_indexes_to_values(digits, values, expected):
    domain = FixedPointColumn(digits)
    np.testing.assert_array_equal(domain.snap_to_grid(values), expected)
    indices = domain._to_indices(values)
    np.testing.assert_array_equal(domain._from_indexes(indices), expected)


def test_snap_to_grid_preserves_shape_and_nonfinite_values_without_clipping():
    domain = FixedPointColumn(1, .4, .7)
    values = np.array([[.26, np.inf], [np.nan, .81]], dtype=np.float32)
    snapped = domain.snap_to_grid(values)
    assert snapped.dtype == np.float64
    np.testing.assert_array_equal(snapped, [[.3, np.inf], [np.nan, .8]])
    np.testing.assert_array_equal(domain._from_indexes(domain._to_indices(values)), snapped)
    assert domain.snap_to_grid(np.float32(.3)) == .3


@pytest.mark.parametrize('digits, bounds, indices, endpoints', [
    (1, (.31, .79), (4, 7), (.4, .7)),
    (2, (1.234, 3.456), (124, 345), (1.24, 3.45)),
    (0, (1.2, 4.8), (2, 4), (2., 4.)),
    (-1, (3., 97.), (1, 9), (10., 90.)),
])
def test_fixed_point_bounds_are_effective_lattice_endpoints(digits, bounds, indices, endpoints):
    domain = FixedPointColumn(digits, *bounds)
    assert domain._index_bounds == indices
    assert all(isinstance(index, int) for index in domain._index_bounds)
    assert (domain.lb, domain.ub) == endpoints
    output, transform = domain.transform.to_int().unpack()
    assert output == IntegerColumn(*indices)
    np.testing.assert_array_equal(transform(endpoints), indices)


@pytest.mark.parametrize('digits, endpoint', [(1, .3), (1, -.3), (2, 1.13), (-1, 30.)])
def test_fixed_point_validation_accepts_endpoint_aliases(digits, endpoint):
    aliases = np.array([np.nextafter(endpoint, -np.inf), endpoint, np.nextafter(endpoint, np.inf)])
    domain = FixedPointColumn(digits, aliases[0], aliases[-1])
    assert domain.lb == domain.ub == endpoint
    assert domain.validate(aliases) is None
    for value in aliases:
        assert domain.validate(value) is None


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('endpoint', [.53, .59])
def test_fixed_point_endpoint_snapping_preserves_float_precision(dtype, endpoint):
    value = dtype(endpoint)
    domain = FixedPointColumn(2, value, value)
    assert domain.lb == domain.ub == endpoint
    assert domain.validate(np.array([value], dtype=dtype)) is None


def test_fixed_point_validation_checks_precision_and_integer_bounds():
    domain = FixedPointColumn(1, 0., .3)
    domain.validate(.1 + .2)
    with pytest.raises(ValueError, match='decimal places'):
        domain.validate(.35)
    with pytest.raises(ValueError, match='within'):
        domain.validate(.4)
    assert FixedPointColumn(1, .300001, .699999)._index_bounds == (3, 7)
    # Cuts outside the lattice tolerance still round inward.
    assert FixedPointColumn(1, .301, .699)._index_bounds == (4, 6)


def test_check_decimals_returns_an_elementwise_mask():
    domain = FixedPointColumn(1)
    values = np.array([[.3, .35], [np.inf, np.nan]])
    np.testing.assert_array_equal(domain.check_decimals(values), [[True, False], [False, False]])
    np.testing.assert_array_equal(
        domain.check_decimals(values, domain._to_indices(values)),
        domain.check_decimals(values),
    )
    assert domain.check_decimals(.1 + .2)
    assert domain.check_decimals(.1 + .2, indices=3)
    assert domain.check_decimals([]).shape == (0,)


@pytest.mark.parametrize('digits, endpoint', [(1, .3), (2, -1.13), (-1, 30.)])
def test_fixed_point_bounds_and_values_share_lattice_tolerance(digits, endpoint):
    domain = FixedPointColumn(digits)
    tolerance = domain.rtol * domain.precision + domain.atol
    aliases = endpoint + np.array([-.5, 0., .5]) * tolerance
    bounded = domain.with_new_bounds(aliases[0], aliases[-1])
    assert bounded.lb == bounded.ub == endpoint
    bounded.validate(aliases)
    assert domain.assume.ge(aliases[-1]).lb == endpoint
    assert domain.assume.le(aliases[0]).ub == endpoint
    _, transform = bounded.transform.to_int().unpack()
    np.testing.assert_array_equal(transform(aliases), np.full(3, bounded._lb_index))
    assert not domain.check_decimals(endpoint + 2 * tolerance)


def test_fixed_point_bounds_use_configured_tolerance():
    domain = FixedPointColumn(1)
    domain.rtol = 0.
    domain.atol = .001
    assert domain.with_new_bounds(.3005, .3008).lb == .3
    assert domain.with_new_bounds(.3005, .3008).ub == .3
    assert domain.with_new_bounds(lower_bound=.302).lb == .4
    domain.validate(.3005)


def test_fixed_point_to_int_replay_does_not_validate_bounds():
    _, transform = FixedPointColumn(1, .4, .7).transform.to_int().unpack()
    np.testing.assert_array_equal(transform([.3, .8]), [3, 8])
    with np.errstate(invalid='ignore'):
        assert transform([np.nan, np.inf, -np.inf]).dtype == np.int64


def test_fixed_point_bound_updates_validate_the_final_pair():
    original = FixedPointColumn(1, 0., 1.)
    updated = original.with_new_bounds(2.11, 2.89)
    assert (original.lb, original.ub) == (0., 1.)
    assert (updated.lb, updated.ub) == (2.2, 2.8)
    updated.lb = 2.31
    updated.ub = 2.79
    assert updated._index_bounds == (24, 27)
    assert (updated.lb, updated.ub) == (2.4, 2.7)


def test_fixed_point_bounds_reject_intervals_without_lattice_points():
    with pytest.raises(ValueError, match='Lower bound'):
        FixedPointColumn(1, .31, .39)
    with pytest.raises(ValueError, match='Lower bound'):
        FixedPointColumn(1).with_new_bounds(.31, .39)


def test_fixed_point_assumptions_preserve_exact_lattice_endpoints():
    assert FixedPointColumn(1).assume.ge(.1 + .2).lb == .3
    assert FixedPointColumn(2).assume.le(1.13).ub == 1.13
    domain = FloatingPointColumn(.31, .79, nullable=True).assume.fixed_point(1)
    assert domain == FixedPointColumn(1, .4, .7, nullable=True)


def test_fixed_point_validation_preserves_missing_and_unbounded_support():
    domain = FixedPointColumn(1, .3, .3, nullable=True)
    domain.validate(pd.Series([pd.NA, .1 + .2], dtype='Float64'))
    domain.validate(np.array([None, .1 + .2], dtype=object))
    domain.validate([])
    domain.validate(np.array([np.nan]))
    unbounded = FixedPointColumn(1)
    assert unbounded._index_bounds == (-np.inf, np.inf)
    unbounded.validate(np.array([-1e6, 1e6]))
    for value in (-np.inf, np.inf):
        assert not unbounded.check_decimals(value)
        with pytest.raises(ValueError, match='decimal places'):
            unbounded.validate(value)


@pytest.mark.parametrize('values, expected, dtype', [
    ([.1, .2], [1, 2], np.int64),
    ([.1, 1e20], [1., 1e21], np.float64),
    ([.1, np.inf], [1., np.inf], np.float64),
])
def test_fixed_point_indices_keep_float64_when_they_do_not_fit_int64(values, expected, dtype):
    indices = FixedPointColumn(1)._to_indices(values)
    assert indices.dtype == dtype
    np.testing.assert_array_equal(indices, expected)


def test_fixed_point_stores_large_scalar_bounds_as_python_ints():
    domain = FixedPointColumn(2, np.int64(10 ** 17), np.int64(10 ** 17))
    assert domain._index_bounds == (10 ** 19, 10 ** 19)
    assert all(isinstance(index, int) for index in domain._index_bounds)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_point_tracked_clipping_accepts_original_endpoint_aliases(dtype):
    values = np.r_[
        np.full(60, np.nextafter(-.3, -np.inf)),
        np.tile(np.array([-.2, -.1, 0., .1, .2]), 5),
        np.full(60, .1 + .2),
    ].astype(dtype)
    fit = ColumnTracker(FixedPointColumn(1), values).infer.quantile_discretize(
        12, left_tail='clipped', right_tail='clipped',
    ).finish()
    transform = fit.transformation
    assert transform.input_domain == FixedPointColumn(1, -.3, .3)
    assert transform.validate(values) is None
    np.testing.assert_array_equal(transform(values), fit.data)
    assert np.all(fit.data[:60] == 0)
    assert np.all(fit.data[-60:] == transform.output_domain.ub)


def test_fixed_point_scaled_atom_membership_uses_integer_bounds():
    _, transform = IntegerColumn(-3, 3).transform.to_fixed_point(1).unpack()
    distribution = transform.pushforward_distribution(randint(-3, 4))
    aliases = np.array([np.nextafter(-.3, -np.inf), .1 + .2])
    np.testing.assert_allclose(distribution.pmf(aliases), [1 / 7, 1 / 7])
    np.testing.assert_allclose(distribution.cdf(aliases), [1 / 7, 1.])
    tolerance = distribution.domain.rtol * distribution.domain.precision + distribution.domain.atol
    aliases = np.array([-.3, .3]) + np.array([-.5, -.5]) * tolerance
    np.testing.assert_allclose(distribution.pmf(aliases), [1 / 7, 1 / 7])
    np.testing.assert_allclose(distribution.cdf(aliases), [1 / 7, 1.])


def test_rounded_point_mass_uses_canonical_coordinates_for_aliases():
    source_domain = FloatingPointColumn(0., 1.)
    _, transform = source_domain.transform.round(1).unpack()
    distribution = transform.pushforward_distribution(Delta(source_domain, .25))
    aliases = np.array([np.nextafter(.2, -np.inf), .2, np.nextafter(.2, np.inf)])
    np.testing.assert_array_equal(distribution.pmf(aliases), [1., 1., 1.])
    np.testing.assert_array_equal(distribution.cdf(aliases), [1., 1., 1.])
    tolerance = distribution.domain.rtol * distribution.domain.precision + distribution.domain.atol
    aliases = .2 + np.array([-.5, 0., .5]) * tolerance
    np.testing.assert_array_equal(distribution.pmf(aliases), [1., 1., 1.])
    np.testing.assert_array_equal(distribution.cdf(aliases), [1., 1., 1.])
    outside = .2 + np.array([-2., 2.]) * tolerance
    np.testing.assert_array_equal(distribution.pmf(outside), [0., 0.])
    np.testing.assert_array_equal(distribution.cdf(outside), [0., 1.])
