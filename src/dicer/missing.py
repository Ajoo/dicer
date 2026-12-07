from __future__ import annotations

from copy import copy

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionDtype

from dicer import domain


_UNSET = object()


def native_missing_value(value_domain):
    """Return a dtype's native missing marker, if it has one."""
    if value_domain.event_size != 1:
        return _UNSET
    if isinstance(
        value_domain,
        (
            domain.FloatingPointColumn,
            domain.FixedPointColumn,
            domain.PandasCategoricalColumn,
        ),
    ):
        if isinstance(value_domain.dtype, ExtensionDtype):
            return value_domain.dtype.na_value
        return np.nan
    if (
        isinstance(value_domain, domain.FiniteOrderedColumn)
        and pd.api.types.is_float_dtype(value_domain.dtype)
    ):
        return np.nan
    if domain._is_pandas_nullable_dtype(value_domain.dtype):
        return value_domain.dtype.na_value
    return _UNSET


def with_missing(value_domain, missing_value=_UNSET):
    """Return a copy with one native or explicitly declared missing marker."""
    if value_domain.event_size != 1:
        raise NotImplementedError(
            'Missing values are only supported for scalar columns.'
        )

    native = native_missing_value(value_domain)
    if missing_value is _UNSET or missing_value is domain._NATIVE_MISSING:
        if native is _UNSET:
            raise TypeError(
                f'{type(value_domain).__name__} requires an explicit '
                'missing value.'
            )
        stored_value = domain._NATIVE_MISSING
    else:
        is_pandas_missing = domain._is_missing_scalar(missing_value)
        if native is not _UNSET and domain.missing_values_equal(
            native,
            missing_value,
        ):
            stored_value = domain._NATIVE_MISSING
        else:
            if is_pandas_missing and missing_value is not None:
                raise ValueError(
                    'This dtype has no native representation for the '
                    'requested missing value.'
                )
            stored_value = missing_value

    if value_domain.is_nullable:
        if domain.missing_values_equal(
            value_domain.missing_value,
            stored_value,
        ):
            return value_domain
        if value_domain.missing_value is domain._NATIVE_MISSING:
            raise ValueError(
                'This column type already has a native missing '
                'representation and cannot declare a second sentinel.'
            )
        raise ValueError(
            'Column already has a different missing value: '
            f'{value_domain.missing_value!r}.'
        )

    if native is not _UNSET and stored_value is not domain._NATIVE_MISSING:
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

    marker = native if stored_value is domain._NATIVE_MISSING else stored_value
    if isinstance(value_domain, domain.FiniteColumn):
        try:
            index = value_domain.index(marker)
        except (TypeError, ValueError):
            index = -1
        if index >= 0:
            value_domain = value_domain.without_value(marker)
    elif isinstance(value_domain, domain.IntegerColumn) and value_domain.finite:
        index = value_domain.index(marker)
        if index >= 0:
            if value_domain.cardinality == 1:
                raise ValueError(
                    'The missing value cannot remove the only value in the '
                    'domain.'
                )
            if marker == value_domain.lb:
                value_domain = value_domain.with_new_bounds(
                    lower_bound=value_domain.lb + 1,
                )
            elif marker == value_domain.ub:
                value_domain = value_domain.with_new_bounds(
                    upper_bound=value_domain.ub - 1,
                )
            else:
                raise ValueError(
                    'An interior missing value would make the integer domain '
                    'non-contiguous.'
                )
    elif value_domain.finite:
        try:
            index = value_domain.index(marker)
        except (TypeError, ValueError):
            index = -1
        if index >= 0:
            raise ValueError(
                'missing_value must not also belong to the finite domain.'
            )

    result = copy(value_domain)
    result.missing_value = stored_value
    return result


def propagate_missing(input_domain, output_domain):
    """Propagate an input marker to an ordinary transformation output."""
    if not input_domain.is_nullable:
        return output_domain
    if output_domain.event_size != 1:
        raise NotImplementedError(
            'This transformation cannot preserve a missing scalar in a '
            'structured output.'
        )

    native = native_missing_value(output_domain)
    if native is not _UNSET:
        return with_missing(output_domain)

    if isinstance(
        output_domain,
        (domain.IntegerColumn, domain.UnorderedIntegerColumn),
    ):
        output_domain = copy(output_domain)
        output_domain.dtype = pd.Int64Dtype()
        return with_missing(output_domain)

    return with_missing(output_domain, input_domain.missing_value)


def replace_missing(value_domain, values, fill_value):
    if isinstance(value_domain.dtype, ExtensionDtype):
        return pd.array(values, dtype=value_domain.dtype).fillna(fill_value)

    result = np.array(values, copy=True)
    result[value_domain.missing_mask(result)] = fill_value
    return result


def infer_missing(value_domain, values):
    if value_domain.is_nullable:
        candidate = value_domain
    else:
        if native_missing_value(value_domain) is _UNSET:
            raise TypeError(
                f'{type(value_domain).__name__} has no intrinsic missing '
                'value to infer.'
            )
        candidate = with_missing(value_domain)

    if np.any(candidate.missing_mask(values)):
        return candidate
    return candidate.observed
