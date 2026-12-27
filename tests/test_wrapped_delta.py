import numpy as np
import pytest

from dicer.domain import FixedPointColumn, FloatingPointColumn, IntegerColumn
from dicer.stats import Delta
from dicer.transform import IdentityTransformation
from dicer.transform.continuous import UnchangedPushedForwardDistribution


def wrap_twice(distribution, domain):
    identity = IdentityTransformation(domain)
    wrapped = UnchangedPushedForwardDistribution(distribution, identity)
    return UnchangedPushedForwardDistribution(wrapped, identity)


def test_wrapped_delta_dequantization_preserves_conditional_endpoints():
    domain = FixedPointColumn(1, 0, 1)
    transform = domain.transform.dequantize(lb=0, ub=1).finish().transformation
    delta = Delta(domain, [.2, .7])
    wrapped = wrap_twice(delta, domain)
    original = transform.pushforward_distribution(delta)
    forwarded = transform.pushforward_distribution(wrapped)
    np.testing.assert_allclose(forwarded.ppf(0), [.15, .65])
    np.testing.assert_allclose(forwarded.ppf(1), [.25, .75])
    np.testing.assert_allclose(forwarded.ppf([.25, .75]), original.ppf([.25, .75]))
    np.testing.assert_allclose(forwarded.cdf([.2, .7]), original.cdf([.2, .7]))


def test_wrapped_delta_inverse_digitize_preserves_quantiles_and_moments():
    transform = FloatingPointColumn(0, 1).transform.digitize([.5]).finish().transformation
    delta = Delta(IntegerColumn(0, 1), np.array([0, 1]))
    wrapped = wrap_twice(delta, transform.output_domain)
    original = transform.inverse.pushforward_distribution(delta)
    forwarded = transform.inverse.pushforward_distribution(wrapped)
    np.testing.assert_allclose(forwarded.ppf(0), [0., .5])
    np.testing.assert_allclose(forwarded.ppf(1), [.5, 1.])
    np.testing.assert_allclose(forwarded.mean(), original.mean())
    np.testing.assert_allclose(forwarded.var(), original.var())
    np.testing.assert_allclose(forwarded.expect(lambda x: x**2), original.expect(lambda x: x**2))


@pytest.mark.parametrize('target', [FloatingPointColumn(0, 1), FixedPointColumn(1, 0, 1)])
def test_to_floating_wrapped_delta_requires_an_atomic_reconstruction_piece(target):
    domain = FixedPointColumn(1, 0, 1)
    conversion = domain.transform.to_floating().finish().transformation
    delta = conversion.pushforward_distribution(Delta(domain, .3))
    with pytest.raises(ValueError, match='zero-width bin'):
        target.transform.digitize(
            [.5], piece_bins=[0, 1, 2], piece_distributions=[delta, None],
        )
