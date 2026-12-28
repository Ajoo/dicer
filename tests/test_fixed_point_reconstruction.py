import numpy as np
import pandas as pd
import pytest
from scipy.integrate import trapezoid
from scipy.stats import uniform

from dicer import FrameTracker
from dicer.domain import FixedPointColumn
from dicer.stats import Delta, FiniteOrderedSupportDistribution, as_distribution
from dicer.transform import IdentityTransformation
from dicer.transform._base import SeriesTransformation


def floating_part(t):
    return (t.transformations[1] if len(t.transformations) == 2
            else SeriesTransformation(t.transformations[0].output_domain, t.transformations[1:]))




def test_identity_and_digitizer_reconstruction():
    domain = FixedPointColumn(1, 0., 1.)
    identity = IdentityTransformation(domain)
    digitize = domain.transform.digitize(np.array([.08])).finish().transformation
    assert identity.inverse.conditional(0.).pmf(0.) == 1.
    assert digitize.inverse.conditional(0).pmf(0.) == 1.
    assert digitize.inverse.conditional(0).pmf(.1) == 0.
    floating_digitize = domain.transform.to_floating().transform.digitize([.08]).finish().transformation.transformations[-1]
    continuous = floating_digitize.inverse.conditional(0)
    np.testing.assert_allclose(continuous.support(), [0., .08])
    assert continuous.pdf(.04) == pytest.approx(12.5)
    mixed = floating_digitize.inverse.conditional([0, 1])
    np.testing.assert_allclose(mixed.cdf([.04, .54]), [.5, .5])
    np.testing.assert_allclose(mixed.ppf(0.), [0., .08])
    np.testing.assert_allclose(mixed.ppf(1.), [.08, 1.])






def test_composed_exact_and_continuous_conditionals():
    t = (FixedPointColumn(1, 0., 1.).transform.affine(2., 0.)
         .transform.affine(3., 1.).finish().transformation)
    law = t.inverse.conditional([1., 2.2])
    np.testing.assert_allclose(law.pmf([0., .2]), 1.)
    assert t.inverse.conditional(1.3).pmf(t.inverse(1.3)) == 1.
    assert floating_part(t).inverse.conditional(1.3).pmf(floating_part(t).inverse(1.3)) == 1.


def test_clip_conditional_on_the_lattice_and_in_the_continuous_model():
    domain = FixedPointColumn(1, 0., 2.)
    t = domain.transform.clip(ub=1., right_dist=as_distribution(uniform(1., 1.))).finish().transformation
    law = t.inverse.conditional(1.)
    grid = np.arange(10, 21) / 10
    assert law.pmf(grid).sum() == pytest.approx(1.)
    np.testing.assert_equal(t(law.rvs(size=500, random_state=42)), np.ones(500))
    assert t.inverse.conditional(.5).pmf(.5) == 1.
    assert floating_part(t).inverse.conditional(1.).pdf(1.5) == 1.



def test_continuous_round_model_can_have_a_singleton_boundary_cell():
    t = FixedPointColumn(2, .25, 1.).transform.round(1).finish().transformation
    law = floating_part(t).inverse.conditional([.2, .3])
    np.testing.assert_allclose(law.pmf(.25), [1., 0.])
    np.testing.assert_allclose(law.cdf(.25), [1., 0.])
    np.testing.assert_allclose(law.pdf(.3), [0., 10.])
    np.testing.assert_allclose(law.ppf(0.), [.25, .25])
    np.testing.assert_allclose(law.ppf(1.), [.25, .35])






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
    np.testing.assert_allclose(conditional.ppf(0.), [.15, .25])
    np.testing.assert_allclose(conditional.ppf(1.), [.25, .35])

    digitized = domain.transform.digitize(np.array([.27, .53])).finish().transformation
    floating_digitize = domain.transform.to_floating().transform.digitize([.27, .53]).finish().transformation.transformations[-1]
    for transformation in (digitized, floating_digitize):
        law = transformation.inverse.conditional([0, 1])
        assert law.support() == (0, 1)
        assert ReflectedDistribution(law).support() == (-1, 0)
    np.testing.assert_allclose(digitized.inverse.conditional([0, 1]).ppf(0), [0., .27])
    np.testing.assert_allclose(digitized.inverse.conditional([0, 1]).ppf(1), [.26, .52])
    continuous = floating_digitize.inverse.conditional([0, 1])
    np.testing.assert_allclose(continuous.ppf(0), [0., .27])
    np.testing.assert_allclose(continuous.ppf(1), [.27, .53])

    dequantized = floating_part(rounded).inverse.conditional([.2, .3])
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
    inverse = t.inverse
    with pytest.raises(ValueError):
        inverse.validate(1.5)
    assert inverse(.55) == .6
    assert floating_part(t).inverse(.55) == .55


def test_digitizer_reconstruction_rejects_nonexistent_codes():
    domain = FixedPointColumn(1, 0., 1.)
    t = domain.transform.digitize(np.array([.5])).finish().transformation
    floating_digitize = domain.transform.to_floating().transform.digitize([.5]).finish().transformation.transformations[-1]
    for transformation in (t, floating_digitize):
        for codes in (.4, -1, 2, [.0, 1.4]):
            with pytest.raises(ValueError, match='[Bb]in code|bin code'):
                transformation.inverse.conditional(codes)


def test_digitize_quantiles_at_cdf_jumps():
    grid = np.arange(101) / 100
    t = FixedPointColumn(2, 0, 1).transform.digitize(
        np.array([.27, .53, .76]),
    ).finish().transformation
    source = FiniteOrderedSupportDistribution(t.output_domain, [.15, .25, .35, .25])
    law = t.pullback_distribution(source)
    np.testing.assert_allclose(law.ppf(law.cdf(grid)), grid, atol=1e-14)


def test_uniform_grid_quantiles_at_and_around_cdf_jumps():
    domain = FixedPointColumn(2, 0, 1)
    t = domain.transform.digitize([.25]).finish().transformation
    law = t.inverse.conditional(0)
    grid = domain._from_indexes(np.arange(25))
    jumps = law.cdf(grid)
    np.testing.assert_array_equal(law.ppf(jumps), grid)
    np.testing.assert_array_equal(law.ppf(np.nextafter(jumps, 0)), grid)
    np.testing.assert_array_equal(law.ppf(np.nextafter(jumps[:-1], 1)), grid[1:])
    assert np.isnan(law.ppf([-0.1, 1.1, np.nan])).all()


def test_floating_digitizer_atom_conditional_statistics():
    from dicer.domain import FloatingPointColumn

    t = FloatingPointColumn(0, 1).transform.digitize([.5, .5]).finish().transformation
    law = t.inverse.conditional(1)
    assert law.mean() == .5
    assert law.var() == 0
    assert law.moment(2) == .25
    assert law.expect(lambda x: x ** 3) == .125


@pytest.mark.parametrize('fitted', [False, True])
def test_fixed_point_digitizer_statistics_match_grid_probabilities(fitted):
    from scipy.stats import norm

    domain = FixedPointColumn(1, 0, 1)
    pieces = ({'piece_bins': [0, 2],
               'piece_distributions': [as_distribution(norm(.4, .2))]}
              if fitted else {})
    t = domain.transform.digitize([.5], **pieces).finish().transformation
    code_law = FiniteOrderedSupportDistribution(t.output_domain, [[.2, .8], [.8, .2]])
    laws = [t.inverse.conditional(0), t.inverse.conditional([0, 1]),
            t.pullback_distribution(code_law)]
    grid = domain._from_indexes(np.arange(11))
    for law in laws:
        points = grid.reshape((-1,) + (1,) * law.ndim)
        probabilities = law.pmf(points)
        expected_mean = np.sum(points * probabilities, axis=0)
        expected_second = np.sum(points ** 2 * probabilities, axis=0)
        np.testing.assert_allclose(law.expect(), expected_mean)
        np.testing.assert_allclose(law.expect(lambda x: x ** 3),
                                   np.sum(points ** 3 * probabilities, axis=0))
        np.testing.assert_allclose(law.mean(), expected_mean)
        np.testing.assert_allclose(law.moment(2), expected_second)
        np.testing.assert_allclose(law.var(), expected_second - expected_mean ** 2)


def test_unbounded_fitted_fixed_point_digitizer_statistics():
    from scipy.stats import norm

    domain = FixedPointColumn(1)
    t = domain.transform.digitize(
        [0.], piece_bins=[0, 1, 2],
        piece_distributions=[as_distribution(norm()), as_distribution(norm())],
    ).finish().transformation
    law = t.inverse.conditional(0)
    grid = domain._from_indexes(np.arange(-100, 0))
    probabilities = law.pmf(grid)
    assert law.mean() == pytest.approx(np.sum(grid * probabilities), abs=1e-9)
    assert law.moment(2) == pytest.approx(np.sum(grid ** 2 * probabilities), abs=1e-9)


def test_fixed_point_distribution_queries_do_not_snap_to_the_grid():
    from dicer.domain import FloatingPointColumn
    from scipy.stats import randint

    fixed = FixedPointColumn(1, 0, 1)
    digitize = fixed.transform.digitize([.6]).finish().transformation
    rounded = FloatingPointColumn(0, 1).transform.round(1).finish().transformation
    to_int = fixed.transform.to_int().finish().transformation
    laws = [
        digitize.inverse.conditional(0),
        digitize.pullback_distribution(
            FiniteOrderedSupportDistribution(digitize.output_domain, [.5, .5])
        ),
        rounded.pushforward_distribution(uniform(0, 1)),
        to_int.pullback_distribution(randint(0, 11)),
    ]
    point = .3
    queries = [np.nextafter(point, -np.inf), point, np.nextafter(point, np.inf)]
    for law in laws:
        mass = law.pmf(point)
        assert mass > 0
        np.testing.assert_allclose(law.pmf(queries), [0, mass, 0])
        below, at, above = law.cdf(queries)
        assert at - below == pytest.approx(mass)
        assert above == pytest.approx(at)


def test_fixed_point_round_pushes_continuous_distributions_as_floats():
    t = FixedPointColumn(2, 0, 1).transform.round(1).finish().transformation
    law = t.pushforward_distribution(uniform(0, 1))
    np.testing.assert_allclose(law.pmf([0., .1, .2, 1.]), [.05, .1, .1, .05])
    np.testing.assert_allclose(law.cdf([0., .1, .2, 1.]), [.05, .15, .25, 1.])
    from dicer.stats import ScipyWrapped

    # Precision on the declared domain does not make a continuous law atomic.
    declared_on_grid = ScipyWrapped(uniform(0, 1), domain=t.input_domain)
    law = t.pushforward_distribution(declared_on_grid)
    np.testing.assert_allclose(law.pmf([0., .1, .2, 1.]), [.05, .1, .1, .05])


def test_batched_fixed_point_unclip_conditional_is_unchecked_like_scalar():
    t = FixedPointColumn(1, 0, 2).transform.clip(
        ub=1., right_dist=as_distribution(uniform(1., 1.)),
    ).finish().transformation
    assert t.inverse.conditional(.55).pmf(.6) == 1.
    np.testing.assert_array_equal(t.inverse.conditional([.55]).pmf([.6]), [1.])
    assert floating_part(t).inverse.conditional(.55).pmf(.55) == 1.


def test_nullable_inverse_pushforward_uses_marked_floating_pipeline():
    frame = pd.DataFrame({'x': [0., .1, .2, 1.]})
    fit = (FrameTracker.from_dataframe(frame).assume['x'].fixed_point(1)
           .transform['x'].to_floating().mark('floating')
           .infer['x'].quantile_discretize(2).finish())
    t = fit.transformation.from_mark('floating')['x']
    source = Delta(t.output_domain, 0)
    expected = t.pullback_distribution(source)
    actual = t.inverse.pushforward_distribution(source)
    np.testing.assert_allclose(actual.pdf(.05), expected.pdf(.05))












def test_uniform_dequantize_requires_recorded_input_distribution():
    t = FixedPointColumn(1, 0, 1).transform.dequantize().finish().transformation
    with pytest.raises(NotImplementedError, match="recorded input values"):
        t.pushforward_distribution(uniform(0, 1))






def test_identity_pullback_preserves_the_probability_law():
    domain = FixedPointColumn(1, 0, 1)
    identity = IdentityTransformation(domain)
    law = as_distribution(identity.pullback_distribution(uniform(0, 1)))
    assert law.pdf(.5) == pytest.approx(1.)
    assert law.pmf(.5) == 0.
    assert identity.inverse.conditional(.24).pmf(.24) == 1.
