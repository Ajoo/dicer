from __future__ import annotations

import numpy as np
import pandas as pd

from dicer import domain
from dicer.tracking import ColumnInferences, I, register_infer


@register_infer(domain.NullableColumn)
class NullableColumnInferences(ColumnInferences):

    def _get_data(self, data=None):
        if data is not None:
            return data
        if self._tracker is not None and self._tracker._tracked_data is not None:
            return self._tracker._tracked_data
        raise ValueError(
            'No data provided. Pass `data=` or use a tracker with tracked data.'
        )

    @I
    def impute(nullable, values, strategy='mode'):
        if not isinstance(strategy, str):
            raise TypeError('strategy must be a string.')
        if strategy not in {'mean', 'median', 'mode'}:
            raise ValueError("strategy must be 'mean', 'median', or 'mode'.")

        input_domain = nullable.unpack('domain')
        series = pd.Series(values, copy=False)
        if series.ndim != 1:
            raise ValueError('Imputation data must be one-dimensional.')
        input_domain.validate(series)
        missing = input_domain.is_missing(series)
        observed = series.iloc[np.flatnonzero(~missing)]
        if observed.empty:
            raise ValueError('Cannot infer imputation from an all-missing column.')

        value_domain = input_domain.value_domain
        if strategy == 'mean':
            if not isinstance(value_domain, domain.FloatingPointColumn):
                raise TypeError(
                    'Mean imputation requires a floating-point value domain.'
                )
            fill_value = np.mean(np.asarray(observed, dtype=np.float64))
        elif strategy == 'median':
            if not isinstance(value_domain, domain.OrderedColumn):
                raise TypeError(
                    'Median imputation requires an ordered value domain.'
                )
            fill_value = np.median(np.asarray(observed))
        else:
            if getattr(value_domain, 'finite', False):
                indexes = np.asarray(value_domain.index(observed), dtype=np.intp)
                counts = np.bincount(
                    indexes,
                    minlength=value_domain.cardinality,
                )
                selected = value_domain.at(np.asarray([np.argmax(counts)]))
                fill_value = selected[0]
            else:
                codes, uniques = pd.factorize(
                    observed,
                    sort=False,
                    use_na_sentinel=False,
                )
                counts = np.bincount(codes)
                fill_value = uniques[np.argmax(counts)]

        return nullable.transform.impute(fill_value)
