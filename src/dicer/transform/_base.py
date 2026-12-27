from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import ClassVar

import numpy as np

from dicer import domain
from dicer._markers import PipelineMark, check_mark_name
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

    def from_mark(self, name):
        """Return the fitted transformation after a named boundary."""
        raise KeyError(f'Unknown pipeline mark {name!r}.')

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

    def conditional(self, x):
        """Returns conditional distribution p(Y|X=x).
        """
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
    ) -> Distribution:
        raise NotImplementedError(
            f'{type(self).__name__} does not implement distribution pullback.'
        )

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

    def apply(self, x, random_state=None):
        return x

    @property
    def output_domain(self):
        return self.input_domain

    def pushforward_distribution(self, distribution):
        return distribution

    def pullback_distribution(self, distribution):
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
        return self.inverse.pushforward_distribution(distribution)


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
    transformations: list[Transformation | PipelineMark]

    def __post_init__(self):
        seen = []
        for step in self.transformations:
            if isinstance(step, PipelineMark):
                check_mark_name(seen, step.name)
                seen.append(step)

    def from_mark(self, name):
        current = self.input_domain
        for index, step in enumerate(self.transformations):
            if isinstance(step, PipelineMark):
                if step.name == name:
                    remaining = self.transformations[index + 1:]
                    if not remaining:
                        return IdentityTransformation(current)
                    return SeriesTransformation(current, list(remaining))
            else:
                current = step.output_domain
        raise KeyError(f'Unknown pipeline mark {name!r}.')

    @cached_property
    def inverse(self):
        steps = [step.inverse for step in reversed(self.transformations)
                 if not isinstance(step, PipelineMark)]
        if not steps:
            return IdentityTransformation(self.input_domain).inverse
        if any(step is None for step in steps):
            return None
        inverse = SeriesTransformation(self.output_domain, steps)
        inverse.inverse = self
        return inverse

    def restrict_output_domain(self, output_domain):
        steps = []
        for transformation in reversed(self.transformations):
            if isinstance(transformation, PipelineMark):
                steps.append(transformation)
                continue
            step = transformation.restrict_output_domain(output_domain)
            steps.append(step)
            output_domain = step.input_domain
        steps.reverse()
        input_domain = output_domain
        for index, transformation in enumerate(steps):
            if isinstance(transformation, PipelineMark):
                continue
            if transformation.input_domain != output_domain:
                transformation = transformation.restrict_input_domain(output_domain)
                steps[index] = transformation
            output_domain = transformation.output_domain
        return SeriesTransformation(input_domain, steps)

    def restrict_input_domain(self, input_domain):
        steps = []
        original_input = input_domain
        for transformation in self.transformations:
            if isinstance(transformation, PipelineMark):
                steps.append(transformation)
                continue
            step = transformation.restrict_input_domain(input_domain)
            steps.append(step)
            input_domain = step.output_domain
        return SeriesTransformation(original_input, steps)

    @property
    def is_deterministic(self):
        return all(t.is_deterministic for t in self.transformations if not isinstance(t, PipelineMark))

    @property
    def is_lossy(self):
        return any(t.is_lossy for t in self.transformations if not isinstance(t, PipelineMark))

    def conditional(self, x):
        steps = [step for step in self.transformations
                 if not isinstance(step, PipelineMark)]
        if not steps:
            return IdentityTransformation(self.input_domain).conditional(x)
        first, *rest = steps
        # TODO: Optimize for deterministic steps
        distribution = first.conditional(x)
        for step in rest:
            distribution = step.pushforward_distribution(distribution)
        return distribution

    def apply(self, x, random_state=None):
        prng = np.random.default_rng(random_state)
        for t in self.transformations:
            if not isinstance(t, PipelineMark):
                x = t.apply(x, random_state=prng)

        return x

    def pushforward_distribution(self, distribution):
        for t in self.transformations:
            if not isinstance(t, PipelineMark):
                distribution = t.pushforward_distribution(distribution)
        return distribution

    def pullback_distribution(self, distribution):
        if self.inverse is not None:
            return self.inverse.pushforward_distribution(distribution)
        for t in reversed(self.transformations):
            if not isinstance(t, PipelineMark):
                distribution = t.pullback_distribution(distribution)
        return distribution

    @property
    def output_domain(self):
        for step in reversed(self.transformations):
            if not isinstance(step, PipelineMark):
                return step.output_domain
        return self.input_domain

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
