import numpy as np
import pytest
from scipy.stats import norm, uniform

from dicer.domain import FloatingPointColumn, FixedPointColumn, IntegerColumn, FiniteOrderedColumn
from dicer.stats import Delta, FiniteOrderedSupportDistribution
from dicer.transform.continuous import AddNoise, Digitize, FinitePrecisionDigitize, Round


def test_affine():
    domain = FloatingPointColumn(-1.0, 2.0)

    transformed_domain, transform = domain.transform.affine(3., -1.).unpack()
    assert transformed_domain == FloatingPointColumn(-4.0, 5.0)

    x = np.array([-1.0, 0.0, 1.5])
    expected = 3.0 * x - 1.0
    np.testing.assert_allclose(transform(x), expected)


def test_affine_rejects_zero_slope():
    with pytest.raises(ValueError, match='nonzero slope'):
        FloatingPointColumn(-1.0, 2.0).transform.affine(0.0, 1.0)


def test_map_without_inverse_rejects_distribution_pushforward():
    _, transform = (
        FloatingPointColumn(0.0, 1.0)
        .transform.map(np.square, lambda x: 2.0 * x)
        .unpack()
    )

    with pytest.raises(NotImplementedError, match='requires f_inv'):
        transform.pushforward_distribution(norm())


def test_transformation_validate_checks_input_domain():
    domain = FloatingPointColumn(0.0, 1.0)
    _, transform = domain.transform.affine(2.0, 0.0).unpack()

    values = np.array([0.0, 0.5, 1.0])
    assert transform.validate(values) is None
    with pytest.raises(ValueError, match='Values must lie within'):
        transform.validate(np.array([-0.1, 0.5]))


def test_decreasing_piecewise_affine():
    domain = FloatingPointColumn(0.0, 2.0)
    xp = np.array([0.0, 1.0, 2.0])
    yp = np.array([3.0, 1.0, 0.0])

    transformed_domain, transform = (
        domain.transform.piecewise_affine(xp, yp).unpack()
    )
    assert transformed_domain == FloatingPointColumn(0.0, 3.0)

    x = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    expected = np.array([3.0, 2.0, 1.0, 0.5, 0.0])
    np.testing.assert_allclose(transform(x), expected)
    np.testing.assert_allclose(transform.inverse(expected), x)


def test_generalized_piecewise_affine_horizontal_and_vertical_pieces():
    domain = FloatingPointColumn(0.0, 2.0)
    xp = np.array([0.0, 1.0, 1.0, 2.0])
    yp = np.array([0.0, 0.0, 1.0, 2.0])

    transformed_domain, transform = (
        domain.transform.generalized_piecewise_affine(xp, yp).unpack()
    )

    assert transformed_domain == FloatingPointColumn(0.0, 2.0)
    np.testing.assert_allclose(transform([0.5, 1.0, 1.5]), [0.0, 0.5, 1.5])
    np.testing.assert_allclose(transform.inverse([0.0, 0.5, 1.5]), [1.0, 1.0, 1.5])
    assert transform.derivative(0.5) == 0.0
    assert np.isposinf(transform.derivative(1.0))

    with pytest.raises(ValueError, match='strictly monotone'):
        domain.transform.piecewise_affine(
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 0.0, 1.0]),
        )


def test_exp():
    domain = FloatingPointColumn(-2.0, 0.1)

    transformed_domain, transform = domain.transform.exp().unpack()
    assert transformed_domain == FloatingPointColumn(np.exp(-2.), np.exp(0.1))

    x = np.array([-2.0, -0.5, 0.1])
    expected = np.exp(x)
    np.testing.assert_allclose(transform(x), expected)


def test_probit():
    domain = FloatingPointColumn(0.0, 0.5)

    transformed_domain, transform = domain.transform.probit().unpack()
    assert transformed_domain == FloatingPointColumn(-float('inf'), 0.)

    x = np.array([0.5])
    expected = np.array([0.0])
    np.testing.assert_array_equal(transform(x), expected)


# TODO: add error and edge cases of no dist
def test_clip():
    domain = FloatingPointColumn(-5.0, 5.0)

    left_dist = uniform(-5.0, 1.0)
    right_dist = uniform(2.0, 3.0)
    transformed_domain, transform = (domain
        .transform.clip(-1., 2., left_dist=left_dist, right_dist=right_dist)
    ).unpack()
    assert transformed_domain == FloatingPointColumn(-1., 2.)

    x = np.array([-4.0, 0.0, 4.0])
    expected = np.array([-1.0, 0.0, 2.0])
    np.testing.assert_allclose(transform(x), expected)


def test_digitize():
    domain = FloatingPointColumn(0.0, 10.0)

    bins = np.array([2.0, 5.0, 8.0])
    transformed_domain, transform = domain.transform.digitize(bins).unpack()
    assert transformed_domain == IntegerColumn(0, 3)

    x = np.array([0.5, 3.0, 6.5, 9.9])
    expected = np.digitize(x, bins)
    np.testing.assert_array_equal(transform(x), expected)


def test_digitize_assigns_duplicated_edges_to_zero_width_bins():
    domain = FloatingPointColumn(0.0, 10.0)
    edges = np.array([0.0, 0.0, 2.7, 5.0, 5.0, 9.0, 10.0])
    transform = Digitize(domain, edges)

    values = np.array([0.0, 1e-9, 2.6, 2.7, 4.9, 5.0, 5.1, 9.0, 10.0])
    np.testing.assert_array_equal(
        transform(values),
        [0, 1, 1, 2, 2, 3, 4, 5, 5],
    )

    upper_atom = Digitize(
        FloatingPointColumn(0.0, 7.0),
        np.array([0.0, 3.0, 7.0, 7.0]),
    )
    assert upper_atom(7.0) == 2


def test_digitize_rejects_an_edge_repeated_more_than_twice():
    with pytest.raises(ValueError, match='at most twice'):
        FloatingPointColumn(0.0, 1.0).transform.digitize(
            np.array([0.0, 0.0, 0.5]),
        )


@pytest.mark.parametrize('digits', [1, 0, -1])
def test_finite_precision_digitize_caches_integer_cuts(digits):
    h = 10. ** -digits
    domain = FixedPointColumn(digits, 0., 10 * h)
    cuts = np.array([2.1, 2.2, 2.3, 3., 3., 7.]) * h
    _, transform = domain.transform.digitize(cuts).unpack()

    assert isinstance(transform, FinitePrecisionDigitize)
    assert np.issubdtype(transform._cut_indices.dtype, np.integer)
    np.testing.assert_array_equal(transform._cut_indices, [3, 3, 3, 3, 4, 7])
    values = np.array([[-5., 0., 1., 2.], [3., 4., 7., 15.]]) * h
    np.testing.assert_array_equal(transform(values), [[0, 0, 0, 0], [4, 5, 6, 6]])
    assert transform(3 * h) == 4
    # Reconstruction retains the original geometry, including empty bins.
    np.testing.assert_array_equal(
        transform.inverse.resolve(fixed_point=False).bins, np.r_[0., cuts, 10 * h],
    )


def test_finite_precision_digitize_uses_lattice_equality_for_boundary_and_interior_atoms():
    domain = FixedPointColumn(1, .3, 1.)
    _, transform = domain.transform.digitize(
        np.array([.3, .7, .7]),
    ).unpack()

    np.testing.assert_array_equal(
        transform([0., .3, np.nextafter(.3, 1.), .4, .7, np.nextafter(.7, 1.), .8, 1.]),
        [0, 0, 0, 1, 2, 2, 3, 3],
    )


def test_digitize_rejects_delta_reconstruction_in_nonzero_width_bin():
    domain = FloatingPointColumn(0., 1.)
    with pytest.raises(ValueError, match='zero-width bin'):
        domain.transform.digitize(
            np.array([.3]), piece_bins=[0, 1, 2],
            piece_distributions=[Delta(domain, .3), None],
        )


def test_finite_precision_digitize_pushforward_matches_lattice_assignment():
    domain = FixedPointColumn(1)
    transform = FinitePrecisionDigitize(
        domain, np.array([-np.inf, .21, .22, .23, .3, .3, .7, np.inf]),
    )
    values = np.sort(np.r_[np.arange(-2, 13) / 10, np.nextafter(.3, 1.)])
    probabilities = np.arange(1, values.size + 1, dtype=float)
    probabilities /= probabilities.sum()
    source = FiniteOrderedSupportDistribution(FiniteOrderedColumn(values), probabilities)
    expected = np.bincount(transform(values), weights=probabilities, minlength=7)

    np.testing.assert_allclose(transform.pushforward_distribution(source).probabilities, expected)
    np.testing.assert_array_equal(transform([-np.inf, np.inf]), [0, 6])


def test_round():
    domain = FloatingPointColumn(0.0, 10.0/3)

    transformed_domain, transform = domain.transform.round(2).unpack()
    assert transformed_domain == FixedPointColumn(2, 0.0, 3.33)

    x = np.random.default_rng(123).uniform(0.0, 10/3, size=1000)
    y = transform(x)
    np.testing.assert_array_equal(y, np.round(x, 2))

    x_new = transform.inverse(y, random_state=123)
    assert np.all(np.abs(x_new - y) <= 0.01/2)
    assert np.all(x_new >= 0)
    assert np.all(x_new <= 10.0/3)


def test_round_uses_decimal_precision_for_bin_boundaries():
    transform = Round(FloatingPointColumn(0.0, 0.02), decimals=2)

    np.testing.assert_allclose(
        transform._pushforward_bins,
        [0.0, 0.005, 0.015, 0.02],
    )
    np.testing.assert_allclose(transform.pullback_lb(np.array([0.0, 0.01, 0.02])),
                               [0.0, 0.005, 0.015])
    np.testing.assert_allclose(transform.pullback_ub(np.array([0.0, 0.01, 0.02])),
                               [0.005, 0.015, 0.02])


def test_add_noise_accepts_scalars_and_preserves_array_shape():
    transform = AddNoise(
        FloatingPointColumn(-1.0, 2.0),
        uniform(loc=-0.25, scale=0.5),
    )
    assert transform.output_domain == FloatingPointColumn(-1.25, 2.25)

    scalar = transform(1.0, random_state=42)
    assert np.ndim(scalar) == 0
    assert 0.75 <= scalar <= 1.25

    values = np.ones((2, 3))
    noisy = transform(values, random_state=42)
    assert noisy.shape == values.shape
    assert np.all((noisy >= 0.75) & (noisy <= 1.25))


def test_add_noise_is_not_registered_as_a_transformation():
    assert not hasattr(FloatingPointColumn().transform, 'add_noise')


# TODO: add tests of .inverse


def test_zero_digit_round_preserves_float_representation_until_to_int():
    source = FloatingPointColumn(-2.7, 3.2)
    output, transform = source.transform.round().unpack()
    assert output == FixedPointColumn(0, -3, 3)
    values = np.array([-2.7, -0.5, 1.5, 3.2])
    rounded = transform.apply(values)
    assert rounded.dtype.kind == 'f'
    np.testing.assert_array_equal(rounded, np.round(values))
    integer_domain, to_int = output.transform.to_int().unpack()
    assert integer_domain == IntegerColumn(-3, 3)
    integers = to_int.apply(rounded)
    assert integers.dtype.kind == 'i'
    np.testing.assert_array_equal(integers, rounded)


def test_fixed_point_digitize_uniform_mass_and_samples_stay_in_the_encoded_bin():
    domain = FixedPointColumn(2, 0., 1.)
    transform = domain.transform.digitize(np.array([.27, .5317, .76])).finish().transformation
    grid = np.arange(101) / 100
    codes = transform(grid)
    probabilities = FiniteOrderedSupportDistribution(transform.output_domain, np.eye(4))
    lattice = transform.pullback_distribution(probabilities)
    expected = (codes[:, None] == np.arange(4)) / np.bincount(codes)

    np.testing.assert_allclose(lattice.pmf(grid[:, None]), expected)
    np.testing.assert_allclose(lattice.cdf(grid[:, None]), expected.cumsum(axis=0), atol=1e-14)
    np.testing.assert_allclose(lattice.ppf(0.), [0., .27, .54, .76])
    np.testing.assert_allclose(lattice.ppf(1.), [.26, .53, .75, 1.])
    samples = lattice.rvs(size=(5000, 4), random_state=0)
    np.testing.assert_array_equal(transform(samples), np.broadcast_to(np.arange(4), samples.shape))
    continuous = transform.pullback_distribution(probabilities, fixed_point=False)
    assert continuous.pdf(.531)[1] == pytest.approx(1 / (.5317 - .27))


def test_fixed_point_digitize_weights_fitted_tail_cells_within_each_bin():
    domain = FixedPointColumn(1)
    transform = domain.transform.digitize(
        np.array([-.22, .45]), piece_bins=[0, 3], piece_distributions=[norm()],
    ).finish().transformation
    codes = np.repeat(np.arange(3), 5000)
    np.testing.assert_array_equal(transform(transform.inverse(codes, random_state=1)), codes)
    grid = np.arange(-2, 5) / 10
    law = transform.pullback_distribution(Delta(transform.output_domain, 1))
    masses = norm.cdf(grid + .05) - norm.cdf(grid - .05)
    np.testing.assert_allclose(law.pmf(grid), masses / masses.sum())
    np.testing.assert_array_equal(law.pmf([-.3, .5]), [0., 0.])
    np.testing.assert_allclose(law.ppf([0., 1.]), [grid[0], grid[-1]])


def test_fixed_point_digitize_rejects_reconstruction_of_unreachable_codes_only():
    domain = FixedPointColumn(0, 0, 4)
    transform = domain.transform.digitize(np.array([1.2, 1.7, 2., 2.])).finish().transformation
    # The cuts leave codes 1 and 2 empty. Code 3 owns the atom at 2.
    with pytest.raises(ValueError, match='Bin 1 contains no lattice points'):
        transform.inverse([0, 1])
    with pytest.raises(ValueError, match='Bin 2 contains no lattice points'):
        transform.pullback_distribution(Delta(transform.output_domain, 2))
    atom = transform.pullback_distribution(Delta(transform.output_domain, 3))
    np.testing.assert_array_equal(atom.pmf(np.arange(5)), [0., 0., 1., 0., 0.])
    np.testing.assert_array_equal(atom.rvs(size=10), np.full(10, 2.))
    raw = transform.inverse.resolve(fixed_point=False)
    assert 1.2 <= raw(1, random_state=0) < 1.7
