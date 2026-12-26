import numpy as np
import pandas as pd
import pytest
from scipy.stats import uniform

from dicer import FrameTracker
from dicer.domain import FixedPointColumn
from dicer.stats import Delta, FiniteOrderedSupportDistribution, as_distribution
from dicer.transform import IdentityTransformation


@pytest.mark.parametrize('digits, coarse', [(2, 1), (1, 0), (0, -1), (-1, -2), (1, 1), (0, 1)])
def test_round_reconstruction_agrees_with_enumerated_forward_fibers(digits, coarse):
    grid = np.arange(-35, 46) / 10**digits
    domain = FixedPointColumn(digits, grid[0], grid[-1])
    t = domain.transform.round(coarse).finish().transformation
    # np.rint here acts on exact integer indices divided by a power of ten.
    expected = np.rint(np.arange(-35, 46) / 10**(digits - coarse)) / 10**coarse
    np.testing.assert_array_equal(t(grid), expected)
    codes, counts = np.unique(expected, return_counts=True)
    owns = expected[:, None] == codes
    conditional = t.inverse.conditional(codes)
    np.testing.assert_allclose(conditional.pmf(grid[:, None]), owns / counts)
    for code, count in zip(codes, counts):
        samples = t.inverse(np.full(512, code), random_state=4)
        np.testing.assert_array_equal(t(samples), code)
        assert np.unique(samples).size == count
    weights = np.arange(1., codes.size + 1)
    weights /= weights.sum()
    output = FiniteOrderedSupportDistribution.from_support(codes, weights)
    mixture = t.pullback_distribution(output)
    masses = (owns / counts) @ weights
    np.testing.assert_allclose(mixture.pmf(grid), masses)
    np.testing.assert_allclose(mixture.cdf(grid), masses.cumsum())
    np.testing.assert_allclose(mixture.ppf(mixture.cdf(grid)), grid)
    pushed = t.pushforward_distribution(FiniteOrderedSupportDistribution.from_support(grid, masses))
    np.testing.assert_allclose(pushed.pmf(codes), weights)
    np.testing.assert_allclose(pushed.cdf(codes), weights.cumsum())


def test_identity_and_digitizer_with_same_single_point_preimage():
    domain = FixedPointColumn(1, 0., 1.)
    identity = IdentityTransformation(domain)
    digitize = domain.transform.digitize(np.array([.08])).finish().transformation
    for fixed_point in (True, False):
        assert identity.inverse.conditional(0., fixed_point=fixed_point).pmf(0.) == 1.
    assert digitize.inverse.conditional(0).pmf(0.) == 1.
    continuous = digitize.inverse.conditional(0, fixed_point=False)
    np.testing.assert_allclose(continuous.support(), [0., .08])
    assert continuous.pdf(.04) == pytest.approx(12.5)
    mixed = digitize.inverse.conditional([0, 1], fixed_point=False)
    np.testing.assert_allclose(mixed.cdf([.04, .54]), [.5, .5])
    np.testing.assert_allclose(mixed.ppf(0.), [0., .08])
    np.testing.assert_allclose(mixed.ppf(1.), [.08, 1.])


def test_round_unbounded_domain_and_nullable_frame_replay():
    frame = pd.DataFrame({'x': [.25, .26, .34, .35, np.nan]})
    t = (FrameTracker.from_dataframe(frame).assume['x'].fixed_point(2)
         .transform['x'].round(1).finish().transformation['x'])
    codes = np.array([-.3, .2, .3])
    grid = t.inverse.conditional(codes)
    np.testing.assert_allclose(grid.pmf([-.25, .25, .35]), [0., 1/11, 0.])
    np.testing.assert_allclose(grid.pmf([-.3, .2, .3]), [1/9, 1/11, 1/9])
    np.testing.assert_allclose(t.inverse.conditional(.3, fixed_point=False).support(), [.25, .35])
    samples = t.inverse([-.3, .2, .3, np.nan], random_state=3)
    np.testing.assert_array_equal(t(samples)[:3], codes)
    assert np.isnan(samples[-1])


def test_finer_round_rejects_an_unreachable_output():
    t = FixedPointColumn(1).transform.round(2).finish().transformation
    with pytest.raises(ValueError):
        t.inverse.conditional(.13)
    with pytest.raises(ValueError):
        t.pullback_distribution(FiniteOrderedSupportDistribution.from_support([.1, .13], [.5, .5]))


def test_composed_exact_and_continuous_conditionals():
    t = (FixedPointColumn(1, 0., 1.).transform.affine(2., 0.)
         .transform.affine(3., 1.).finish().transformation)
    law = t.inverse.conditional([1., 2.2])
    np.testing.assert_allclose(law.pmf([0., .2]), 1.)
    with pytest.raises(ValueError, match='no fixed-point preimage'):
        t.inverse.conditional(1.3)
    assert t.inverse.conditional(1.3, fixed_point=False).pmf(t.inverse(1.3, fixed_point=False)) == 1.


def test_clip_conditional_on_the_lattice_and_in_the_continuous_model():
    domain = FixedPointColumn(1, 0., 2.)
    t = domain.transform.clip(ub=1., right_dist=as_distribution(uniform(1., 1.))).finish().transformation
    law = t.inverse.conditional(1.)
    grid = np.arange(10, 21) / 10
    assert law.pmf(grid).sum() == pytest.approx(1.)
    np.testing.assert_equal(t(law.rvs(size=500, random_state=42)), np.ones(500))
    assert t.inverse.conditional(.5).pmf(.5) == 1.
    assert t.inverse.conditional(1., fixed_point=False).pdf(1.5) == 1.



def test_continuous_round_model_can_have_a_singleton_boundary_cell():
    t = FixedPointColumn(2, .25, 1.).transform.round(1).finish().transformation
    law = t.inverse.conditional([.2, .3], fixed_point=False)
    np.testing.assert_allclose(law.pmf(.25), [1., 0.])
    np.testing.assert_allclose(law.cdf(.25), [1., 0.])
    np.testing.assert_allclose(law.pdf(.3), [0., 10.])
    np.testing.assert_allclose(law.ppf(0.), [.25, .25])
    np.testing.assert_allclose(law.ppf(1.), [.25, .35])


def test_two_rounds_sample_and_score_the_same_composed_law():
    grid = np.arange(-100, 101) / 100
    t = (FixedPointColumn(2, -1, 1).transform.round(1).transform.round(0)
         .finish().transformation)
    codes = np.array([-1., 0., 1.])
    law = t.inverse.conditional(codes)
    mass = law.pmf(grid[:, None])
    np.testing.assert_allclose(mass.sum(axis=0), 1.)
    np.testing.assert_array_equal(mass > 0, t(grid)[:, None] == codes)
    samples = t.inverse(np.tile(codes, (1000, 1)), random_state=5)
    np.testing.assert_array_equal(t(samples), np.broadcast_to(codes, samples.shape))


def test_round_reconstruction_canonicalizes_finite_support_aliases():
    t = FixedPointColumn(2, 0, 1).transform.round(1).finish().transformation
    source = FiniteOrderedSupportDistribution.from_support([.2, .1 + .2], [.4, .6])
    pulled = t.pullback_distribution(source)
    np.testing.assert_allclose(pulled.pmf([.2, .3]), [.4/11, .6/9])


def test_batched_reconstruction_support_is_the_scalar_domain():
    from dicer.domain import FloatingPointColumn
    from dicer.stats import ReflectedDistribution

    delta = Delta(FloatingPointColumn(0, 1), [.2, .7])
    assert delta.support() == (0, 1)
    reflected = ReflectedDistribution(delta)
    assert reflected.support() == (-1, 0)
    np.testing.assert_array_equal(reflected.cdf([-.3, -.6]), [0., 1.])

    domain = FixedPointColumn(2, 0, 1)
    rounded = domain.transform.round(1).finish().transformation
    conditional = rounded.inverse.conditional([.2, .3])
    assert conditional.support() == (0, 1)
    assert ReflectedDistribution(conditional).support() == (-1, 0)
    np.testing.assert_allclose(conditional.ppf(0.), [.15, .26])
    np.testing.assert_allclose(conditional.ppf(1.), [.25, .34])

    digitized = domain.transform.digitize(np.array([.27, .53])).finish().transformation
    for fixed_point in (True, False):
        law = digitized.inverse.conditional([0, 1], fixed_point=fixed_point)
        assert law.support() == (0, 1)
        assert ReflectedDistribution(law).support() == (-1, 0)
    np.testing.assert_allclose(digitized.inverse.conditional([0, 1]).ppf(0), [0., .27])
    np.testing.assert_allclose(digitized.inverse.conditional([0, 1]).ppf(1), [.26, .52])
    continuous = digitized.inverse.conditional([0, 1], fixed_point=False)
    np.testing.assert_allclose(continuous.ppf(0), [0., .27])
    np.testing.assert_allclose(continuous.ppf(1), [.27, .53])

    dequantized = rounded.inverse.conditional([.2, .3], fixed_point=False)
    assert dequantized.support() == (0, 1)
    assert ReflectedDistribution(dequantized).support() == (-1, 0)
    np.testing.assert_allclose(dequantized.ppf(0), [.15, .25])
    np.testing.assert_allclose(dequantized.ppf(1), [.25, .35])


def test_conditional_and_inverse_replay_leave_domain_validation_explicit():
    from dicer.domain import FloatingPointColumn
    from dicer.transform.continuous import Unclip

    inverse = Unclip(
        FloatingPointColumn(0., 1.), lb=0., ub=1.,
        left_dist=as_distribution(uniform(-1., 1.)),
        right_dist=as_distribution(uniform(1., 1.)),
    )
    with pytest.raises(ValueError):
        inverse.validate([-0.5, 1.5])
    samples = inverse([-0.5, 1.5], random_state=0)
    assert -1 <= samples[0] <= 0
    assert 1 <= samples[1] <= 2
    laws = inverse.conditional([-0.5, 1.5])
    np.testing.assert_allclose(laws.pdf([-.5, 1.5]), [1., 1.])
    assert inverse.conditional(-.5).pdf(-.5) == 1.
    assert inverse.conditional(1.5).pdf(1.5) == 1.

    identity = IdentityTransformation(FloatingPointColumn(0., 1.))
    with pytest.raises(ValueError):
        identity.validate(2.)
    assert identity.conditional(2.).pmf(2.) == 1.
    with pytest.raises(ValueError):
        Delta(identity.output_domain, 2.)


def test_fixed_point_unclip_replay_does_not_validate_observed_values():
    domain = FixedPointColumn(1, 0., 2.)
    t = domain.transform.clip(ub=1., right_dist=as_distribution(uniform(1., 1.))).finish().transformation
    inverse = t.inverse.resolve()
    with pytest.raises(ValueError):
        inverse.validate(.55)
    assert inverse(.55) == .55


def test_digitizer_reconstruction_rejects_nonexistent_codes():
    domain = FixedPointColumn(1, 0., 1.)
    t = domain.transform.digitize(np.array([.5])).finish().transformation
    for fixed_point in (True, False):
        for codes in (.4, -1, 2, [.0, 1.4]):
            with pytest.raises(ValueError, match='[Bb]in code|bin code'):
                t.inverse.conditional(codes, fixed_point=fixed_point)
