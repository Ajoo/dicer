from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from dicer import domain
from dicer.missing import active_missing_adapter, missing_adapter
from dicer.tracking import ColumnTransformations, register_transform
from dicer.transform._base import Transformation


@dataclass
class MissingAwareTransformation(Transformation):
    """Lift a scalar transformation over a column's missing element."""

    transformation: Transformation
    target_domain: domain.Column

    @property
    def is_deterministic(self):
        return self.transformation.is_deterministic

    @property
    def is_lossy(self):
        return self.transformation.is_lossy

    def __call__(self, values, random_state=None, **options):
        return self.apply(
            values,
            random_state=random_state,
            **options,
        )

    def apply(self, values, random_state=None, **options):
        if options:
            return self.resolve(**options).apply(
                values,
                random_state=random_state,
            )
        values = np.asarray(values)
        input_missing = active_missing_adapter(self.input_domain)
        output_missing = active_missing_adapter(self.output_domain)
        missing = input_missing.mask(values)
        observed = values[~missing]
        if observed.size == 0:
            transformed = np.empty(0)
        else:
            transformed = self.transformation.apply(
                observed,
                random_state=random_state,
            )
        return output_missing.restore(transformed, missing)

    @property
    def output_domain(self):
        return self.target_domain

    def restrict_output_domain(self, output_domain):
        output_missing = active_missing_adapter(output_domain)
        input_missing = active_missing_adapter(self.input_domain)
        inner = self.transformation.restrict_output_domain(
            output_missing.value_domain,
        )
        input_domain = input_missing.rewrap(inner.input_domain)
        return MissingAwareTransformation(input_domain, inner, output_domain)

    def restrict_input_domain(self, input_domain):
        input_missing = active_missing_adapter(input_domain)
        inner = self.transformation.restrict_input_domain(
            input_missing.value_domain,
        )
        output_domain = input_missing.output_domain(inner.output_domain)
        return MissingAwareTransformation(input_domain, inner, output_domain)

    def pushforward_distribution(self, distribution):
        pushed = self.transformation.pushforward_distribution(distribution)
        if active_missing_adapter(self.output_domain).native:
            try:
                pushed.domain = self.output_domain
            except AttributeError:
                # Some distribution adapters derive their domain from an
                # underlying frozen distribution. Missingness is not modeled
                # as probability mass by this lift, so their observed-value
                # domain remains valid.
                pass
        return pushed

    def pullback_distribution(self, distribution, **options):
        pulled = self.transformation.pullback_distribution(
            distribution,
            **options,
        )
        if active_missing_adapter(self.input_domain).native:
            try:
                pulled.domain = self.input_domain
            except AttributeError:
                pass
        return pulled

    def resolve(self, **options):
        resolved = self.transformation.resolve(**options)
        if resolved is self.transformation:
            return self
        missing = active_missing_adapter(self.input_domain)
        return MissingAwareTransformation(
            self.input_domain,
            resolved,
            missing.output_domain(resolved.output_domain),
        )

    def __getattr__(self, name):
        return getattr(self.transformation, name)


def lift_transformation(transformation, input_domain):
    """Lift a fitted scalar transformation over missing input values."""
    missing = active_missing_adapter(input_domain)
    output_domain = missing.output_domain(transformation.output_domain)
    lifted = MissingAwareTransformation(
        input_domain,
        transformation,
        output_domain,
    )
    if transformation.inverse is not None:
        inverse = MissingAwareTransformation(
            output_domain,
            transformation.inverse,
            input_domain,
        )
        lifted.with_inverse(inverse)
    return lifted


@dataclass
class Impute(Transformation):
    fill_value: object
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        missing = active_missing_adapter(self.input_domain)
        if missing is None:
            raise TypeError('Impute requires a nullable input domain.')
        if (
            domain._is_missing_scalar(self.fill_value)
            or missing.mask([self.fill_value])[0]
        ):
            raise ValueError('The imputation value must not be missing.')
        missing.value_domain.validate([self.fill_value])

    def apply(self, values, random_state=None):
        missing = active_missing_adapter(self.input_domain)
        return missing.replace(values, self.fill_value)

    @property
    def output_domain(self):
        return active_missing_adapter(self.input_domain).value_domain

    def restrict_output_domain(self, output_domain):
        missing = active_missing_adapter(self.input_domain)
        input_domain = missing.rewrap(output_domain)
        return Impute(input_domain, self.fill_value)

    def restrict_input_domain(self, input_domain):
        if active_missing_adapter(input_domain) is None:
            raise TypeError('Restricted imputation input must remain nullable.')
        return Impute(input_domain, self.fill_value)


@dataclass
class MissingIndicator(Transformation):
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        if active_missing_adapter(self.input_domain) is None:
            raise TypeError('MissingIndicator requires a nullable input domain.')

    def apply(self, values, random_state=None):
        missing = active_missing_adapter(self.input_domain)
        return missing.mask(values).astype(np.uint8)

    @property
    def output_domain(self):
        return domain.UnorderedIntegerColumn(2, dtype=np.dtype(np.uint8))


@dataclass
class AsMissingValue(Transformation):
    """Map one pandas category to the dtype's native missing value."""

    value: object
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        if not isinstance(self.input_domain, domain.PandasCategoricalColumn):
            raise TypeError(
                'AsMissingValue requires a pandas categorical input domain.'
            )
        try:
            index = self.input_domain.index(self.value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f'{self.value!r} is not a category in the input domain.'
            ) from error
        if index < 0:
            raise ValueError(
                f'{self.value!r} is not a category in the input domain.'
            )
        self._output_domain = missing_adapter(
            self.input_domain.without_value(self.value),
        ).set_enabled(True)

    def apply(self, values, random_state=None):
        return pd.Categorical(values, dtype=self.output_domain.dtype)

    @property
    def output_domain(self):
        return self._output_domain


@register_transform(domain.NullableColumn)
class NullableColumnTransformations(ColumnTransformations):
    """Delegate ordinary transforms to the non-missing value domain."""

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        transformations = self.domain.value_domain._Transformations(
            self.domain.value_domain,
        )
        method = getattr(transformations, name, None)
        if method is None:
            raise AttributeError(
                f'{self.domain.value_domain} has no {name} transform method.'
            )

        def lifted(*args, **kwargs):
            transformation = method(*args, **kwargs)
            return self._finalize_transform(
                lift_transformation(transformation, self.domain)
            )

        return lifted
