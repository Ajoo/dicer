from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionDtype

from dicer import domain
from dicer.tracking import ColumnTransformations, register_transform
from dicer.transform._base import Transformation


def _value_domain(nullable):
    if isinstance(nullable, domain.NullableColumn):
        return nullable.value_domain
    return nullable.with_nullable(False)


def _native_nullable_integer(integer):
    result = copy(integer)
    result.dtype = pd.Int64Dtype()
    result.is_nullable = True
    return result


def _nullable_output(output_domain, sentinel=None):
    if output_domain.event_size != 1:
        raise NotImplementedError(
            'This transformation cannot preserve a missing scalar in a '
            'structured output. Impute first or define explicit structured '
            'missing-value semantics.'
        )
    if output_domain.supports_native_missing:
        return output_domain.with_nullable(True)
    if isinstance(
        output_domain,
        (domain.IntegerColumn, domain.UnorderedIntegerColumn),
    ):
        return _native_nullable_integer(output_domain)
    if sentinel is not None:
        return domain.NullableColumn(output_domain, sentinel)
    raise NotImplementedError(
        f'{type(output_domain).__name__} cannot represent the preserved '
        'missing values. Impute before this transformation.'
    )


def _restore_missing(output_domain, observed, missing):
    observed_positions = np.flatnonzero(~missing)
    observed = np.asarray(observed)
    if observed.shape[:1] != (observed_positions.size,):
        raise ValueError(
            'A missing-preserving transformation must retain the row count.'
        )

    if isinstance(output_domain, domain.NullableColumn):
        result = np.empty(missing.size, dtype=object)
        result[:] = output_domain.missing_value
        result[observed_positions] = observed
        return result

    result = np.empty(missing.size, dtype=object)
    result[:] = output_domain.missing_value
    result[observed_positions] = observed
    if isinstance(output_domain, domain.PandasCategoricalColumn):
        return pd.Categorical(result, dtype=output_domain.dtype)
    if isinstance(output_domain.dtype, ExtensionDtype):
        return pd.array(result, dtype=output_domain.dtype)

    dtype = output_domain.dtype
    if dtype is None or not pd.api.types.is_float_dtype(dtype):
        dtype = np.dtype(np.float64)
    return np.asarray(result, dtype=dtype)


def _rebuild_nullable(template, value_domain):
    if isinstance(template, domain.NullableColumn):
        return template.with_value_domain(value_domain)
    return value_domain.with_nullable(True)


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
        missing = self.input_domain.is_missing(values)
        observed = values[~missing]
        if observed.size == 0:
            transformed = np.empty(0)
        else:
            transformed = self.transformation.apply(
                observed,
                random_state=random_state,
            )
        return _restore_missing(self.output_domain, transformed, missing)

    @property
    def output_domain(self):
        return self.target_domain

    def restrict_output_domain(self, output_domain):
        inner_output = _value_domain(output_domain)
        inner = self.transformation.restrict_output_domain(inner_output)
        input_domain = _rebuild_nullable(
            self.input_domain,
            inner.input_domain,
        )
        return MissingAwareTransformation(input_domain, inner, output_domain)

    def restrict_input_domain(self, input_domain):
        inner_input = _value_domain(input_domain)
        inner = self.transformation.restrict_input_domain(inner_input)
        sentinel = (
            input_domain.missing_value
            if isinstance(input_domain, domain.NullableColumn)
            else None
        )
        output_domain = _nullable_output(inner.output_domain, sentinel)
        return MissingAwareTransformation(input_domain, inner, output_domain)

    def pushforward_distribution(self, distribution):
        pushed = self.transformation.pushforward_distribution(distribution)
        if not isinstance(self.output_domain, domain.NullableColumn):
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
        if not isinstance(self.input_domain, domain.NullableColumn):
            try:
                pulled.domain = self.input_domain
            except AttributeError:
                pass
        return pulled

    def resolve(self, **options):
        resolved = self.transformation.resolve(**options)
        if resolved is self.transformation:
            return self
        sentinel = (
            self.input_domain.missing_value
            if isinstance(self.input_domain, domain.NullableColumn)
            else None
        )
        return MissingAwareTransformation(
            self.input_domain,
            resolved,
            _nullable_output(resolved.output_domain, sentinel),
        )

    def __getattr__(self, name):
        return getattr(self.transformation, name)


def lift_transformation(transformation, input_domain):
    """Lift a fitted scalar transformation over missing input values."""
    sentinel = (
        input_domain.missing_value
        if isinstance(input_domain, domain.NullableColumn)
        else None
    )
    output_domain = _nullable_output(transformation.output_domain, sentinel)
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


def _replace_missing(input_domain, values, fill_value):
    missing = input_domain.is_missing(values)
    if not isinstance(input_domain, domain.NullableColumn):
        if isinstance(input_domain.dtype, ExtensionDtype):
            return pd.Series(
                values,
                dtype=input_domain.dtype,
                copy=True,
            ).fillna(fill_value).array

    if isinstance(values, (pd.Series, pd.api.extensions.ExtensionArray)):
        result = pd.Series(values, copy=True)
        result.iloc[np.flatnonzero(missing)] = fill_value
        return result.array

    result = np.array(values, copy=True)
    result[missing] = fill_value
    return result


@dataclass
class Impute(Transformation):
    fill_value: object
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        if not self.input_domain.is_nullable:
            raise TypeError('Impute requires a nullable input domain.')
        is_null_fill = pd.isna(self.fill_value)
        if not isinstance(is_null_fill, (bool, np.bool_)):
            raise TypeError('The imputation value must be a scalar.')
        if is_null_fill or self.input_domain.is_missing([self.fill_value])[0]:
            raise ValueError('The imputation value must not be missing.')
        _value_domain(self.input_domain).validate([self.fill_value])

    def apply(self, values, random_state=None):
        return _replace_missing(self.input_domain, values, self.fill_value)

    @property
    def output_domain(self):
        return _value_domain(self.input_domain)

    def restrict_output_domain(self, output_domain):
        input_domain = _rebuild_nullable(self.input_domain, output_domain)
        return Impute(input_domain, self.fill_value)

    def restrict_input_domain(self, input_domain):
        if not input_domain.is_nullable:
            raise TypeError('Restricted imputation input must remain nullable.')
        return Impute(input_domain, self.fill_value)


@dataclass
class MissingIndicator(Transformation):
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        if not self.input_domain.is_nullable:
            raise TypeError('MissingIndicator requires a nullable input domain.')

    def apply(self, values, random_state=None):
        return self.input_domain.is_missing(values).astype(np.uint8)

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
        self._output_domain = (
            self.input_domain
            .without_value(self.value)
            .with_nullable(True)
        )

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
