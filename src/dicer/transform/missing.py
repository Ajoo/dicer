from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionDtype

from dicer import domain
from dicer.missing import (
    native_missing_value,
    propagate_missing,
    with_missing,
    _UNSET,
)
from dicer.transform._base import Transformation


def replace_missing(input_domain, output_domain, values, fill_value):
    if isinstance(output_domain, domain.PandasCategoricalColumn):
        values = pd.Categorical(values, dtype=output_domain.dtype)
        return values.fillna(fill_value)
    if isinstance(output_domain.dtype, ExtensionDtype):
        return pd.array(values, dtype=output_domain.dtype).fillna(fill_value)

    result = np.array(values, dtype=output_domain.dtype, copy=True)
    result[input_domain.missing_mask(values)] = fill_value
    return result


@dataclass
class MissingAwareTransformation(Transformation):
    """Lift a scalar transformation over a column's missing element."""

    transformation: Transformation

    @property
    def is_deterministic(self):
        return self.transformation.is_deterministic

    @property
    def is_lossy(self):
        return self.transformation.is_lossy

    def apply(self, values, random_state=None):
        values = np.asarray(values)
        missing = self.input_domain.missing_mask(values)
        observed = values[~missing]
        if observed.size == 0:
            transformed = np.empty(0)
        else:
            transformed = self.transformation.apply(
                observed,
                random_state=random_state,
            )
        return self._restore_missing(transformed, missing)

    def _restore_missing(self, observed, missing):
        output_domain = self.output_domain
        marker = output_domain.missing_value
        if marker is domain._NATIVE_MISSING:
            marker = native_missing_value(output_domain)
            if marker is _UNSET:
                raise TypeError(
                    f'{type(output_domain).__name__} has no native missing '
                    'value.'
                )

        result = np.empty(missing.size, dtype=object)
        result[:] = marker
        result[~missing] = observed

        if output_domain.missing_value is not domain._NATIVE_MISSING:
            return result
        if isinstance(output_domain, domain.PandasCategoricalColumn):
            return pd.Categorical(result, dtype=output_domain.dtype)
        if isinstance(output_domain.dtype, ExtensionDtype):
            return pd.array(result, dtype=output_domain.dtype)
        dtype = np.float64 if output_domain.dtype is None else output_domain.dtype
        return np.asarray(result, dtype=dtype)

    @property
    def output_domain(self):
        return propagate_missing(
            self.input_domain,
            self.transformation.output_domain,
        )

    def restrict_output_domain(self, output_domain):
        inner = self.transformation.restrict_output_domain(
            output_domain.observed,
        )
        input_domain = with_missing(
            inner.input_domain,
            self.input_domain.missing_value,
        )
        return lift_transformation(inner, input_domain)

    def restrict_input_domain(self, input_domain):
        inner = self.transformation.restrict_input_domain(
            input_domain.observed,
        )
        return lift_transformation(inner, input_domain)

    def conditional(self, x):
        if np.any(self.input_domain.missing_mask(x)):
            raise ValueError(
                'A conditional distribution requires an observed input value.'
            )
        return self.transformation.conditional(x)

    def pushforward_distribution(self, distribution):
        return self.transformation.pushforward_distribution(distribution)

    def pullback_distribution(self, distribution):
        return self.transformation.pullback_distribution(distribution)

    def __getattr__(self, name):
        return getattr(self.transformation, name)


def lift_transformation(transformation, input_domain):
    """Lift a fitted scalar transformation over missing input values."""
    lifted = MissingAwareTransformation(input_domain, transformation)
    if transformation.inverse is not None:
        inverse = MissingAwareTransformation(
            lifted.output_domain,
            transformation.inverse,
        )
        lifted.with_inverse(inverse)
    return lifted


class _ObservedFillInverse(Transformation):
    """Reconstruct imputed values as observed values."""

    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = False

    @property
    def output_domain(self):
        return self.inverse.input_domain

    def apply(self, values, random_state=None):
        return values

    def pushforward_distribution(self, distribution):
        return distribution

    def pullback_distribution(self, distribution):
        return distribution


@dataclass
class FillMissing(Transformation):
    """Replace missing values with one supplied observed value."""

    fill_value: object
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        if not self.input_domain.is_nullable:
            raise TypeError('FillMissing requires a nullable input domain.')
        if (
            domain._is_missing_scalar(self.fill_value)
            or self.input_domain.missing_mask([self.fill_value])[0]
        ):
            raise ValueError('The fill value must not be missing.')
        try:
            self.input_domain.observed.validate(self.fill_value)
        except (TypeError, ValueError):
            pass
        else:
            self.with_inverse(_ObservedFillInverse(self.output_domain))

    def apply(self, values, random_state=None):
        return replace_missing(
            self.input_domain,
            self.output_domain,
            values,
            self.fill_value,
        )

    def pushforward_distribution(self, distribution):
        """Return the unchanged distribution over observed input values."""
        return distribution

    def pullback_distribution(self, distribution, **options):
        """Return the unchanged distribution over observed output values."""
        if self.inverse is None:
            raise NotImplementedError(
                'FillMissing cannot pull back distributions when the fill value '
                'extends the observed input domain.'
            )
        return distribution

    @property
    def output_domain(self):
        return self.input_domain.observed.with_value(self.fill_value)

    def restrict_output_domain(self, output_domain):
        output_domain.validate(self.fill_value)
        observed = self.input_domain.observed
        if isinstance(observed, domain.OrderedColumn) and isinstance(output_domain, domain.OrderedColumn):
            lower = max(observed.lb, output_domain.lb)
            upper = min(observed.ub, output_domain.ub)
            if lower > upper:
                raise NotImplementedError('Cannot represent a domain with only missing values.')
            observed = observed.with_new_bounds(lower, upper)
        elif isinstance(observed, domain.FiniteColumn) and isinstance(output_domain, domain.FiniteColumn):
            excluded = [value for value in observed.values if output_domain.index(value) < 0]
            if len(excluded) == observed.cardinality:
                raise NotImplementedError('Cannot represent a domain with only missing values.')
            for value in excluded:
                observed = observed.without_value(value)
        else:
            observed = output_domain
        input_domain = with_missing(
            observed,
            self.input_domain.missing_value,
        )
        return FillMissing(input_domain, self.fill_value)

    def restrict_input_domain(self, input_domain):
        if not input_domain.is_nullable:
            raise TypeError('Restricted FillMissing input must remain nullable.')
        return FillMissing(input_domain, self.fill_value)


@dataclass
class MissingIndicator(Transformation):
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        if not self.input_domain.is_nullable:
            raise TypeError('MissingIndicator requires a nullable input domain.')

    def apply(self, values, random_state=None):
        return self.input_domain.missing_mask(values).astype(np.uint8)

    @property
    def output_domain(self):
        return domain.UnorderedIntegerColumn(2, dtype=np.dtype(np.uint8))


@dataclass
class ToNativeMissing(Transformation):
    """Map one pandas category to the dtype's native missing value."""

    value: object
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        if not isinstance(self.input_domain, domain.PandasCategoricalColumn):
            raise TypeError(
                'ToNativeMissing requires a pandas categorical input domain.'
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

    def apply(self, values, random_state=None):
        return pd.Categorical(values, dtype=self.output_domain.dtype)

    @property
    def output_domain(self):
        return with_missing(
            self.input_domain.without_value(self.value),
        )
