from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionDtype

from dicer import domain


_UNSET = object()


def _supports_native_missing(value_domain):
    if value_domain.event_size != 1:
        return False
    if isinstance(value_domain, domain.NullableColumn):
        return False
    if isinstance(
        value_domain,
        (
            domain.FloatingPointColumn,
            domain.FixedPointColumn,
            domain.PandasCategoricalColumn,
        ),
    ):
        return True
    if isinstance(value_domain, domain.FiniteOrderedColumn):
        return pd.api.types.is_float_dtype(value_domain.dtype)
    return domain._is_pandas_nullable_dtype(value_domain.dtype)


def _make_native_nullable(value_domain):
    if value_domain.event_size != 1:
        raise NotImplementedError(
            'This transformation cannot preserve a missing scalar in a '
            'structured output.'
        )
    adapter = missing_adapter(value_domain)
    if isinstance(adapter, NativeMissing):
        return adapter.set_enabled(True)

    if isinstance(
        value_domain,
        (domain.IntegerColumn, domain.UnorderedIntegerColumn),
    ):
        result = copy(value_domain)
        result.dtype = pd.Int64Dtype()
        result.is_nullable = True
        return result

    raise NotImplementedError(
        f'{type(value_domain).__name__} cannot represent preserved missing '
        'values. Fill missing values before this transformation.'
    )


@dataclass(frozen=True)
class NativeMissing:
    domain: domain.Column
    native = True

    @property
    def enabled(self):
        return self.domain.is_nullable

    @property
    def value_domain(self):
        return self.set_enabled(False)

    @property
    def missing_value(self):
        if isinstance(self.domain.dtype, ExtensionDtype):
            return self.domain.dtype.na_value
        return np.nan

    def mask(self, values):
        return pd.isna(values)

    def set_enabled(self, enabled):
        result = copy(self.domain)
        result.is_nullable = bool(enabled)
        return result

    def rewrap(self, value_domain):
        return _make_native_nullable(value_domain)

    def output_domain(self, value_domain):
        return self.rewrap(value_domain)

    def restore(self, observed, missing):
        result = np.empty(missing.size, dtype=object)
        result[:] = self.missing_value
        result[~missing] = observed

        if isinstance(self.domain, domain.PandasCategoricalColumn):
            return pd.Categorical(result, dtype=self.domain.dtype)
        if isinstance(self.domain.dtype, ExtensionDtype):
            return pd.array(result, dtype=self.domain.dtype)
        dtype = np.float64 if self.domain.dtype is None else self.domain.dtype
        return np.asarray(result, dtype=dtype)

    def replace(self, values, fill_value):
        if isinstance(self.domain.dtype, ExtensionDtype):
            return pd.array(values, dtype=self.domain.dtype).fillna(fill_value)

        result = np.array(values, copy=True)
        result[self.mask(result)] = fill_value
        return result


@dataclass(frozen=True)
class SentinelMissing:
    domain: domain.NullableColumn
    native = False
    enabled = True

    @property
    def value_domain(self):
        return self.domain.value_domain

    @property
    def missing_value(self):
        return self.domain.missing_value

    def mask(self, values):
        values = np.asarray(values)
        if pd.isna(self.missing_value):
            return pd.isna(values)

        missing = pd.isna(values)
        matches = np.zeros(values.shape, dtype=bool)
        matches[~missing] = values[~missing] == self.missing_value
        return matches

    def set_enabled(self, enabled):
        return self.domain if enabled else self.value_domain

    def rewrap(self, value_domain):
        return domain.NullableColumn(value_domain, self.missing_value)

    def output_domain(self, value_domain):
        adapter = missing_adapter(value_domain)
        if isinstance(adapter, NativeMissing) or isinstance(
            value_domain,
            (domain.IntegerColumn, domain.UnorderedIntegerColumn),
        ):
            return _make_native_nullable(value_domain)
        return self.rewrap(value_domain)

    def restore(self, observed, missing):
        result = np.empty(missing.size, dtype=object)
        result[:] = self.missing_value
        result[~missing] = observed
        return result

    def replace(self, values, fill_value):
        result = np.array(values, copy=True)
        result[self.mask(result)] = fill_value
        return result


def missing_adapter(value_domain):
    """Return the missing representation supported by a domain, if any."""
    if isinstance(value_domain, domain.NullableColumn):
        return SentinelMissing(value_domain)
    if _supports_native_missing(value_domain):
        return NativeMissing(value_domain)
    return None


def active_missing_adapter(value_domain):
    adapter = missing_adapter(value_domain)
    if adapter is None or not adapter.enabled:
        return None
    return adapter


def observed_domain(value_domain):
    """Return the domain conditional on the value being observed."""
    adapter = active_missing_adapter(value_domain)
    return value_domain if adapter is None else adapter.value_domain


def observed_values(value_domain, values):
    values = np.asarray(values)
    adapter = missing_adapter(value_domain)

    if adapter is None:
        if np.any(pd.isna(values)):
            raise ValueError('Missing values are not allowed by this domain.')
        return values

    missing = adapter.mask(values)
    if not adapter.enabled:
        if np.any(missing):
            raise ValueError('Missing values are not allowed by this domain.')
        return values
    return values[~missing]


def assume_missing(value_domain, value=_UNSET):
    """Enable native missingness or declare one explicit sentinel."""
    adapter = missing_adapter(value_domain)

    if value is _UNSET:
        if adapter is None:
            raise TypeError(
                f'{type(value_domain).__name__} requires an explicit '
                'missing value.'
            )
        return adapter.set_enabled(True)

    domain._is_missing_scalar(value)

    if isinstance(adapter, SentinelMissing):
        if not domain.missing_values_equal(adapter.missing_value, value):
            raise ValueError(
                'Column already has a different missing value: '
                f'{adapter.missing_value!r}.'
            )
        return value_domain

    if isinstance(adapter, NativeMissing):
        if domain.missing_values_equal(value, adapter.missing_value):
            return adapter.set_enabled(True)
        if isinstance(value_domain, domain.PandasCategoricalColumn):
            raise ValueError(
                'Pandas categorical columns have a native missing '
                'representation. To treat a category as missing, use '
                '.transform.as_missing_value(value).'
            )
        raise ValueError(
            'This column type already has a native missing representation '
            'and cannot declare a second sentinel.'
        )

    if isinstance(value_domain, domain.FiniteColumn):
        try:
            index = value_domain.index(value)
        except (TypeError, ValueError):
            index = -1
        if index >= 0:
            value_domain = value_domain.without_value(value)
    return domain.NullableColumn(value_domain, value)


def infer_missing(value_domain, values):
    adapter = missing_adapter(value_domain)
    if adapter is None:
        raise TypeError(
            f'{type(value_domain).__name__} has no intrinsic missing value '
            'to infer.'
        )
    return adapter.set_enabled(np.any(adapter.mask(values)))
