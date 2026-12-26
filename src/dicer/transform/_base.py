from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import ClassVar

import numpy as np

from dicer import domain
from dicer.stats import Distribution, Delta


@dataclass
class Transformation:
    input_domain: domain.Column
    inverse: Transformation | None = field(default=None, init=False, repr=False)
    is_deterministic: ClassVar[bool]
    is_lossy: ClassVar[bool]

    def __call__(self, x, random_state=None):
        return self.apply(x, random_state=random_state)

    def apply(self, x, random_state=None):
        raise NotImplementedError

    def validate(self, x) -> None:
        """Validate values against this transformation's input domain."""
        self.input_domain.validate(x)

    def restrict_output_domain(self, output_domain):
        """Return a rebuilt transformation with a narrower output domain."""
        raise NotImplementedError(
            f'{type(self).__name__} cannot propagate output domain restrictions.'
        )

    def restrict_input_domain(self, input_domain):
        """Rebuild after an upstream domain restriction."""
        raise NotImplementedError(
            f'{type(self).__name__} cannot propagate input domain restrictions.'
        )

    def conditional(self, x, **options):
        """Returns conditional distribution p(Y|X=x).
        """
        if options:
            return self.resolve(**options).conditional(x)
        if not self.is_deterministic:
            # Requires specific implementation by subclass
            raise NotImplementedError

        # default case for deterministic
        y = self.apply(x)
        output_domain = self.output_domain
        if isinstance(output_domain, domain.VectorColumn):
            raise NotImplementedError(
                'Distributions over grouped columns are not implemented.'
            )
        return Delta._unchecked(output_domain, y)

    def pushforward_distribution(self, distribution: Distribution) -> Distribution:
        raise NotImplementedError(
            f'{type(self).__name__} does not implement distribution pushforward.'
        )

    def pullback_distribution(
        self,
        distribution: Distribution,
        **options,
    ) -> Distribution:
        raise NotImplementedError(
            f'{type(self).__name__} does not implement distribution pullback.'
        )

    def resolve(self, **options) -> Transformation:
        """Resolve configuration options to a concrete transformation."""
        return self

    def with_inverse(self, inverse: Transformation):
        self.inverse = inverse
        inverse.inverse = self
        return self

    def __mul__(self, other):
        if isinstance(other, SeriesTransformation):
            return NotImplemented  # should call other.__rmul__

        assert other.output_domain == self.input_domain
        return SeriesTransformation(other.input_domain, [other, self])


@dataclass
class IdentityTransformation(Transformation):
    """Identity mapping used when fitting a tracker with no transformations."""

    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = False

    def __post_init__(self):
        self.inverse = self

    def resolve(self, *, fixed_point=True):
        if not fixed_point and isinstance(self.input_domain, domain.FixedPointColumn):
            return IdentityTransformation(domain.FloatingPointColumn(self.input_domain.lb, self.input_domain.ub))
        return self

    def apply(self, x, random_state=None):
        return x

    @property
    def output_domain(self):
        return self.input_domain

    def pushforward_distribution(self, distribution):
        return distribution

    def pullback_distribution(self, distribution, **options):
        return distribution


class OrderedMixin:

    def pullback_lb(self, y):
        if self.inverse is None:
            raise NotImplementedError

        if self.inverse.is_deterministic:
            return self.inverse.apply(y)
        return self.inverse.conditional(y).support()[0]

    def pullback_ub(self, y):
        if self.inverse is None:
            raise NotImplementedError

        if self.inverse.is_deterministic:
            return self.inverse.apply(y)
        return self.inverse.conditional(y).support()[1]


class PushforwardMixin:

    def pushforward_distribution(self, distribution: Distribution) -> Distribution:
        """Pushes-forward through the transformation a distribution over the input domain.

        Parameters
        ----------
        distribution : Distribution
            distribution over the input domain.

        Returns
        -------
        Distribution
            distribution over the output domain.
        """
        return type(self)._Pushforward(distribution, self)

    def pullback_distribution(
        self,
        distribution: Distribution,
        **options,
    ) -> Distribution:
        """Pulls-back through the transformation a distribution over the output domain.

        Parameters
        ----------
        distribution : Distribution
            distribution over the output domain.

        Returns
        -------
        Distribution
            distribution over the input domain.
        """
        if self.inverse is None:
            raise NotImplementedError(
                "pullback_distribution requires an inverse transformation."
            )
        inverse = self.inverse.resolve(**options)
        return inverse.pushforward_distribution(distribution)


class PullbackMixin:

    def pushforward_distribution(self, distribution: Distribution) -> Distribution:
        """Pushes-forward through the transformation a distribution over the input domain.

        Parameters
        ----------
        distribution : Distribution
            distribution over the input domain.

        Returns
        -------
        Distribution
            distribution over the output domain.
        """
        if self.inverse is None:
            raise NotImplementedError(
                "pullback_distribution requires an inverse transformation."
            )
        return self.inverse.pullback_distribution(distribution)

    def pullback_distribution(
        self,
        distribution: Distribution,
        **options,
    ) -> Distribution:
        """Pulls-back through the transformation a distribution over the output domain.

        Parameters
        ----------
        distribution : Distribution
            distribution over the output domain.

        Returns
        -------
        Distribution
            distribution over the input domain.
        """
        return type(self)._Pullback(distribution, self)


@dataclass
class SeriesTransformation(Transformation):
    transformations: list[Transformation]

    @cached_property
    def inverse(self):
        steps = [step.inverse for step in reversed(self.transformations)]
        if any(step is None for step in steps):
            return None
        inverse = SeriesTransformation(self.output_domain, steps)
        inverse.inverse = self
        return inverse

    def restrict_output_domain(self, output_domain):
        steps = []
        for transformation in reversed(self.transformations):
            step = transformation.restrict_output_domain(output_domain)
            steps.append(step)
            output_domain = step.input_domain
        steps.reverse()
        return SeriesTransformation(steps[0].input_domain, steps)

    def restrict_input_domain(self, input_domain):
        steps = []
        for transformation in self.transformations:
            step = transformation.restrict_input_domain(input_domain)
            steps.append(step)
            input_domain = step.output_domain
        return SeriesTransformation(steps[0].input_domain, steps)

    @property
    def is_deterministic(self):
        return all(t.is_deterministic for t in self.transformations)

    @property
    def is_lossy(self):
        return any(t.is_lossy for t in self.transformations)

    def resolve(self, **options):
        if not options:
            return self
        steps = [step.resolve(**options) for step in self.transformations]
        return SeriesTransformation(steps[0].input_domain, steps)

    def conditional(self, x, **options):
        first, *rest = self.resolve(**options).transformations
        # TODO: Optimize for deterministic steps
        distribution = first.conditional(x)
        for step in rest:
            distribution = step.pushforward_distribution(distribution)
        return distribution

    def __call__(self, x, random_state=None, **options):
        return self.apply(x, random_state=random_state, **options)

    def apply(self, x, random_state=None, **options):
        if options:
            return self.resolve(**options).apply(x, random_state=random_state)
        prng = np.random.default_rng(random_state)
        for t in self.transformations:
            x = t.apply(x, random_state=prng)

        return x

    def pushforward_distribution(self, distribution, **options):
        for t in self.resolve(**options).transformations:
            distribution = t.pushforward_distribution(distribution)
        return distribution

    def pullback_distribution(self, distribution, **options):
        for t in reversed(self.transformations):
            distribution = t.pullback_distribution(distribution, **options)
        return distribution

    @property
    def output_domain(self):
        return self.transformations[-1].output_domain

    def __mul__(self, other):
        assert other.output_domain == self.input_domain

        if isinstance(other, SeriesTransformation):
            transformations = [*other.transformations, *self.transformations]
        else:
            transformations = [other, *self.transformations]
        return SeriesTransformation(other.input_domain, transformations)

    def __rmul__(self, other):
        assert self.output_domain == other.input_domain
        transformations = [*self.transformations, other]
        return SeriesTransformation(self.input_domain, transformations)


@dataclass
class FixedPointReconstruction(Transformation):
    """Two reconstruction laws fitted by the forward transformation."""

    lattice: Transformation
    continuous: Transformation

    def resolve(self, *, fixed_point=True):
        if not isinstance(fixed_point, (bool, np.bool_)):
            raise TypeError(f'fixed_point must be a boolean; got {fixed_point!r}.')
        return self.lattice if fixed_point else self.continuous

    def __call__(self, x, random_state=None, **options):
        return self.apply(x, random_state=random_state, **options)

    def apply(self, x, random_state=None, **options):
        return self.resolve(**options).apply(x, random_state=random_state)

    def pushforward_distribution(self, distribution, **options):
        return self.resolve(**options).pushforward_distribution(distribution)

    def conditional(self, x, **options):
        return self.resolve(**options).conditional(x)

    def pullback_distribution(self, distribution, **options):
        return self.resolve(**options).pullback_distribution(
            distribution,
            **options,
        )

    def output_domain_for(self, **options):
        return self.resolve(**options).output_domain

    @property
    def output_domain(self):
        return self.output_domain_for()

    @property
    def is_deterministic(self):
        return self.resolve().is_deterministic

    @property
    def is_lossy(self):
        return self.resolve().is_lossy
