"""Fixed-point domains with negative digits (multiples of 10, 100, ...)."""

import numpy as np
import pandas as pd
import pytest

from dicer.domain import Column, FixedPointColumn, FloatingPointColumn
from dicer.stats import FiniteSupportDistribution
from dicer.tracking import ColumnTracker


def test_constructor_accepts_negative_digits():
    domain = FixedPointColumn(-1, 0.0, 100.0)
    assert domain.decimals == -1
    assert domain == FixedPointColumn(-1.0, 0.0, 100.0)
    assert domain != FixedPointColumn(0, 0.0, 100.0)


def test_validate_requires_multiples():
    domain = FixedPointColumn(-2, 0.0, 1000.0)
    domain.validate(np.array([0.0, 100.0, 1000.0]))
    with pytest.raises(ValueError, match='multiples of 100'):
        domain.validate(np.array([150.0]))


def test_assume_quantizes_bounds_to_multiples():
    domain = (Column
        .from_dtype(np.float64)
        .assume.fixed_point(-1)
        .assume.ge(3.0)
        .assume.le(97.0)
    )
    assert domain.decimals == -1
    assert domain.lb == pytest.approx(10.0)
    assert domain.ub == pytest.approx(90.0)


def test_infer_finds_negative_digits_only_when_allowed():
    data = np.array([0.0, 10.0, 30.0, 70.0, 100.0])
    default = FloatingPointColumn().infer.fixed_point(data=data)
    assert default.unpack('domain').decimals == 0

    coarse = FloatingPointColumn().infer.fixed_point(data=data, min_digits=-3)
    assert coarse.unpack('domain').decimals == -1


def test_to_int_divides_by_step():
    domain, to_int = (Column
        .from_dtype(np.float64)
        .assume.fixed_point(-1)
        .assume.ge(10.0)
        .assume.le(90.0)
        .transform.to_int()
        .unpack()
    )
    np.testing.assert_array_equal(to_int.apply(np.array([10.0, 50.0, 90.0])), [1, 5, 9])
    assert to_int.output_domain.lb == 1 and to_int.output_domain.ub == 9


def test_lattice_pullback_only_charges_multiples():
    rng = np.random.default_rng(0)
    y = pd.Series(10.0 * rng.integers(0, 11, size=500))
    fit = (ColumnTracker
        .from_series(y)
        .infer.lb()
        .infer.ub()
        .infer.fixed_point(min_digits=-2)
        .infer.quantile_discretize(4)
        .finish()
    )
    transform = fit.transformation
    assert transform.input_domain.decimals == -1

    n_codes = transform.output_domain.ub + 1
    codes = FiniteSupportDistribution(
        transform.output_domain, np.full(n_codes, 1.0 / n_codes),
    )
    y_dist = transform.pullback_distribution(codes)
    grid = np.arange(0.0, 101.0)
    mass = y_dist.pmf(grid)
    assert mass.sum() == pytest.approx(1.0)
    assert np.all(mass[grid % 10 != 0] == 0)
    assert np.all(mass[grid % 10 == 0] > 0)
