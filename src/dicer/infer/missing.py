from __future__ import annotations

import numpy as np
import pandas as pd

from dicer import domain
from dicer.missing import active_missing_adapter
from dicer.tracking import (
    ColumnInferences,
    ColumnTracker,
    _run_inference,
    register_infer,
)
from dicer.transform.missing import lift_transformation


def infer_impute(nullable, values, strategy='mode'):
    """Fit an imputation value from the observed part of a nullable column."""
    if not isinstance(strategy, str):
        raise TypeError('strategy must be a string.')
    if strategy not in {'mean', 'median', 'mode'}:
        raise ValueError("strategy must be 'mean', 'median', or 'mode'.")

    input_domain = nullable.unpack('domain')
    missing = active_missing_adapter(input_domain)
    if missing is None:
        raise TypeError('Imputation requires a nullable input domain.')

    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError('Imputation data must be one-dimensional.')
    input_domain.validate(values)
    observed = values[~missing.mask(values)]
    if observed.size == 0:
        raise ValueError('Cannot infer imputation from an all-missing column.')

    value_domain = missing.value_domain

    if strategy == 'mean':
        if not isinstance(value_domain, domain.FloatingPointColumn):
            raise TypeError(
                'Mean imputation requires a floating-point value domain.'
            )
        fill_value = np.mean(observed)
    elif strategy == 'median':
        if not isinstance(value_domain, domain.OrderedColumn):
            raise TypeError(
                'Median imputation requires an ordered value domain.'
            )
        fill_value = np.median(observed)
    else:
        if value_domain.finite:
            indexes = np.asarray(value_domain.index(observed), dtype=np.intp)
            counts = np.bincount(
                indexes,
                minlength=value_domain.cardinality,
            )
            fill_value = value_domain.at(np.argmax(counts))
        else:
            codes, uniques = pd.factorize(
                observed,
                sort=False,
                use_na_sentinel=False,
            )
            counts = np.bincount(codes)
            fill_value = uniques[np.argmax(counts)]

    return nullable.transform.fill_missing(fill_value)


@register_infer(domain.NullableColumn)
class MissingColumnInferences(ColumnInferences):
    """Fit value-domain inferences on jointly observed rows."""

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        missing = active_missing_adapter(self.domain)
        value_domain = missing.value_domain
        inference_type = value_domain._Inferences
        infer_method = getattr(inference_type, name, None)
        if infer_method is None:
            raise AttributeError(
                f'{value_domain} has no {name} infer method.'
            )

        def lifted(*args, data=None, **kwargs):
            fit_tracker = ColumnTracker(value_domain)
            inferences = inference_type(fit_tracker)
            result = _run_inference(
                inferences,
                infer_method.__wrapped__,
                *args,
                data=self._get_raw_data(data),
                primary_domain=self.domain,
                **kwargs,
            )

            if isinstance(result, domain.Column):
                return self._finalize_assume(
                    missing.rewrap(result)
                )

            result_domain = result.unpack('domain')
            transformation = result.unpack('transformations')
            if transformation is None:
                return self._finalize_assume(
                    missing.rewrap(result_domain)
                )

            input_domain = missing.rewrap(
                transformation.input_domain
            )
            tracker = self._tracker._with_domain(input_domain)
            return tracker._apply_transform(
                lift_transformation(transformation, input_domain)
            )

        return lifted
