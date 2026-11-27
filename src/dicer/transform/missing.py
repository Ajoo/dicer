from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from dicer import domain
from dicer.tracking import ColumnTransformations, T, register_transform
from dicer.transform._base import Transformation


def _replace_missing(values, missing, fill_value):
    """Replace by position while preserving pandas extension dtypes."""
    if isinstance(values, (pd.Series, pd.api.extensions.ExtensionArray)):
        series = pd.Series(values, copy=True)
        result = series.mask(missing, fill_value)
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
        if not isinstance(self.input_domain, domain.NullableColumn):
            raise TypeError('Impute requires a NullableColumn input domain.')
        is_null_fill = pd.isna(self.fill_value)
        if not isinstance(is_null_fill, (bool, np.bool_)):
            raise TypeError('The imputation value must be a scalar.')
        if is_null_fill:
            raise ValueError('The imputation value must not be missing.')
        if self.input_domain.is_missing([self.fill_value])[0]:
            raise ValueError('The imputation value must not be missing.')
        self.input_domain.value_domain.validate(
            pd.Series([self.fill_value])
        )

    def apply(self, values, random_state=None):
        missing = self.input_domain.is_missing(values)
        return _replace_missing(values, missing, self.fill_value)

    @property
    def output_domain(self):
        return self.input_domain.value_domain

    def restrict_output_domain(self, output_domain):
        return Impute(
            self.input_domain.with_value_domain(output_domain),
            self.fill_value,
        )

    def restrict_input_domain(self, input_domain):
        if not isinstance(input_domain, domain.NullableColumn):
            raise TypeError('Restricted imputation input must remain nullable.')
        if not domain.missing_values_equal(
            input_domain.missing_value,
            self.input_domain.missing_value,
        ):
            raise ValueError('Restricted imputation input changed missing_value.')
        return Impute(input_domain, self.fill_value)


@dataclass
class MissingIndicator(Transformation):
    is_deterministic: ClassVar[bool] = True
    is_lossy: ClassVar[bool] = True

    def __post_init__(self):
        if not isinstance(self.input_domain, domain.NullableColumn):
            raise TypeError(
                'MissingIndicator requires a NullableColumn input domain.'
            )

    def apply(self, values, random_state=None):
        return self.input_domain.is_missing(values).astype(np.uint8)

    @property
    def output_domain(self):
        return domain.UnorderedIntegerColumn(2, dtype=np.dtype(np.uint8))


@register_transform(domain.NullableColumn)
class NullableColumnTransformations(ColumnTransformations):

    @T
    def impute(input_domain, fill_value):
        return Impute(input_domain, fill_value)

    @T
    def missing_indicator(input_domain):
        return MissingIndicator(input_domain)
