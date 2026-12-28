import numpy as np
import pytest
from scipy.stats import norm, uniform

from dicer.domain import FloatingPointColumn, FixedPointColumn, IntegerColumn, FiniteOrderedColumn
from dicer.stats import Delta, FiniteOrderedSupportDistribution
from dicer.transform.continuous import AddNoise, Digitize, FixedPointToFloating, Round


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
def test_fixed_point_digitize_uses_grid_indices(digits):
    h = 10. ** -digits
    domain = FixedPointColumn(digits, 0., 10 * h)
    cuts = np.array([2.1, 2.2, 2.3, 3., 3., 7.]) * h
    _, transform = domain.transform.digitize(cuts).unpack()
    np.testing.assert_array_equal(transform.bins, np.r_[0., cuts, 10 * h])
    values = np.array([[-5., 0., 1., 2.], [3., 4., 7., 15.]]) * h
    np.testing.assert_array_equal(transform(values), [[0, 0, 0, 0], [4, 5, 6, 6]])


def test_digitize_rejects_delta_reconstruction_in_nonzero_width_bin():
    domain = FloatingPointColumn(0., 1.)
    with pytest.raises(ValueError, match='zero-width bin'):
        domain.transform.digitize(
            np.array([.3]), piece_bins=[0, 1, 2],
            piece_distributions=[Delta(domain, .3), None],
        )


def test_fixed_point_digitize_pushforward_matches_recorded_values():
    domain = FixedPointColumn(1)
    transform = domain.transform.digitize(
        np.array([.21, .22, .23, .3, .3, .7]),
        piece_bins=[0, 7], piece_distributions=[norm()],
    ).finish().transformation
    values = np.sort(np.r_[np.arange(-2, 13) / 10, np.nextafter(.3, 1.)])
    probabilities = np.arange(1, values.size + 1, dtype=float)
    probabilities /= probabilities.sum()
    source = FiniteOrderedSupportDistribution(FiniteOrderedColumn(values), probabilities)
    expected = np.bincount(transform(values), weights=probabilities, minlength=7)
    np.testing.assert_allclose(transform.pushforward_distribution(source).probabilities, expected)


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


def test_fixed_point_digitize_reconstructs_uniformly_on_the_grid():
    domain = FixedPointColumn(2, 0., 1.)
    transform = domain.transform.digitize(np.array([.27])).finish().transformation
    law = transform.inverse.conditional(0)
    np.testing.assert_allclose(law.pmf([0., .26, .27]), [1/27, 1/27, 0.])
    samples = law.rvs(size=5000, random_state=0)
    assert np.all(domain.check_decimals(samples))
    np.testing.assert_array_equal(transform(samples), 0)
    floating = domain.transform.to_floating().transform.digitize([.27]).finish().transformation
    assert floating.transformations[-1].inverse.conditional(0).pdf(.1) == pytest.approx(1 / .27)


def test_fixed_point_digitize_preserves_off_grid_atom_edges():
    domain = FixedPointColumn(1, 0., 1.)
    transform = domain.transform.digitize(np.array([.34, .34])).finish().transformation
    np.testing.assert_array_equal(transform([.3, .4]), [0, 2])
    with pytest.raises(ValueError, match='contains no lattice points'):
        transform.inverse.conditional(1)
    floating = domain.transform.to_floating().transform.digitize([.34, .34]).finish().transformation
    assert floating.transformations[-1].inverse.conditional(1).pmf(.34) == 1.


def test_fixed_point_digitize_fitted_tails_reconstruct_within_bin():
    domain = FixedPointColumn(1, -2, 2)
    transform = domain.transform.digitize(
        [-.22, .45], piece_bins=[0, 3], piece_distributions=[norm()],
    ).finish().transformation
    law = transform.inverse.conditional(1)
    grid = np.arange(-2, 5) / 10
    mass = norm.cdf(grid + .05) - norm.cdf(grid - .05)
    np.testing.assert_allclose(law.pmf(grid), mass / mass.sum())
    assert law.support() == (-2, 2)
    samples = law.rvs(size=5000, random_state=5)
    np.testing.assert_array_equal(transform(samples), 1)
    for value, probability in zip(grid, law.pmf(grid)):
        assert np.mean(samples == value) == pytest.approx(probability, abs=.02)


def test_fixed_point_digitize_empty_atom_bin_is_only_an_error_when_used():
    domain = FixedPointColumn(1, 0, 1)
    transform = domain.transform.digitize([.34, .34]).finish().transformation
    source = FiniteOrderedSupportDistribution(transform.output_domain, [1., 0., 0.])
    assert transform.pullback_distribution(source).pmf(.3) > 0.
    with pytest.raises(ValueError, match='contains no lattice points'):
        transform.inverse.conditional(1)


def test_fixed_point_digitize_defers_empty_fitted_mass_until_bin_is_used():
    domain = FixedPointColumn(1, 0, 1)
    transform = domain.transform.digitize(
        [.5], piece_bins=[0, 2], piece_distributions=[uniform(0, .2)],
    ).finish().transformation
    source = FiniteOrderedSupportDistribution(transform.output_domain, [1., 0.])
    law = transform.pullback_distribution(source)
    assert law.pmf(.1) > 0.
    np.testing.assert_array_equal(transform(law.rvs(size=200, random_state=0)), 0)
    with pytest.raises(ValueError, match='fitted distribution has no mass'):
        transform.inverse.conditional(1)
    with pytest.raises(ValueError, match='fitted distribution has no mass'):
        transform.pullback_distribution(
            FiniteOrderedSupportDistribution(transform.output_domain, [0., 1.]),
        )


def test_fixed_point_digitize_fitted_cells_respect_source_bounds():
    domain = FixedPointColumn(1, 0, 1)
    transform = domain.transform.digitize(
        [.5], piece_bins=[0, 2], piece_distributions=[uniform(-.5, 2.)],
    ).finish().transformation
    law = transform.inverse.conditional(0)
    np.testing.assert_allclose(law.pmf([0., .1, .2, .3, .4]), [1/9, 2/9, 2/9, 2/9, 2/9])
    assert law.support() == (0, 1)
    samples = law.rvs(size=1000, random_state=3)
    assert samples.min() >= 0 and samples.max() <= 1
    np.testing.assert_array_equal(transform(samples), 0)


def test_fixed_point_digitize_does_not_construct_a_continuous_inverse(monkeypatch):
    import dicer.transform.continuous as continuous

    def fail(*args, **kwargs):
        pytest.fail('Fixed-point digitization should build its own inverse.')

    monkeypatch.setattr(continuous, 'ContinuousInverseDigitize', fail)
    domain = FixedPointColumn(1, 0, 1)
    transform = domain.transform.digitize(
        [.5], piece_bins=[0, 2], piece_distributions=[norm()],
    ).finish().transformation
    samples = transform.inverse(np.array([0, 1]), random_state=4)
    np.testing.assert_array_equal(transform(samples), [0, 1])


@pytest.mark.parametrize('domain', [FloatingPointColumn(0, 1), FixedPointColumn(1, 0, 1)])
def test_digitize_piece_partition_is_validated_for_both_representations(domain):
    with pytest.raises(ValueError, match='piece_bins must partition'):
        domain.transform.digitize([.5], piece_bins=[0, 1], piece_distributions=[None])
