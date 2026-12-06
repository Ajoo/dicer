from __future__ import annotations

import numpy as np
import pandas as pd

from dicer import domain
from dicer.missing import active_missing_adapter
from dicer.tracking import ColumnInferences, ObservedColumn, register_infer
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

    return nullable.transform.fill_missing(fill_value)


@register_infer(domain.NullableColumn)
class NullableColumnInferences(ColumnInferences):
    """Fit ordinary inferences on the declared sentinel's observed values."""

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        inferences = self.domain.value_domain._Inferences(
            self.domain.value_domain,
        )
        method = getattr(inferences, name, None)
        if method is None:
            raise AttributeError(
                f'{self.domain.value_domain} has no {name} infer method.'
            )

        def lifted(*args, data=None, **kwargs):
            missing = active_missing_adapter(self.domain)
            values = np.asarray(self._get_raw_data(data))
            keep = ~missing.mask(values)
            aligned = {}
            for argument, observation in kwargs.items():
                if not isinstance(observation, ObservedColumn):
                    continue
                observation_values = np.asarray(observation.values)
                if len(observation_values) != len(values):
                    raise ValueError(
                        f'{argument} observations must align with inference data.'
                    )
                observation_missing = active_missing_adapter(
                    observation.domain,
                )
                if observation_missing is not None:
                    keep &= ~observation_missing.mask(observation_values)
                aligned[argument] = (observation, observation_values)

            observed = values[keep]
            for argument, (observation, observation_values) in aligned.items():
                kwargs[argument] = ObservedColumn(
                    observation.domain,
                    observation_values[keep],
                )
            result = method(*args, data=observed, **kwargs)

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
