import numpy as np
import pandas as pd
import pytest

from dicer.domain import (
    FixedPointColumn,
    FloatingPointColumn,
    IntegerColumn,
    PandasCategoricalColumn,
)
from dicer.datasets import tabarena


def _categorical(values):
    return pd.Series(values, dtype="category")


def test_airfoil_domain_by_name_and_openml_id(monkeypatch):
    data = pd.DataFrame({
        "frequency": pd.Series([200, 20000], dtype=np.int64),
        "attack-angle": _categorical(["0.0", "22.2"]),
        "chord-length": [0.0254, 0.3048],
        "free-stream-velocity": [31.7, 71.3],
        "suction-side-displacement-thickness": [0.000400682, 0.0584113],
        "scaled-sound-pressure": [103.380, 140.987],
    })
    monkeypatch.setattr(tabarena, "get_dataset", lambda dataset: data)

    domain = tabarena.get_domain("airfoil_self_noise")
    by_id = tabarena.get_domain(46904)

    assert domain == by_id
    assert domain["frequency"] == IntegerColumn(0)
    assert domain["chord-length"] == FixedPointColumn(4, 0.0)
    assert domain["free-stream-velocity"] == FixedPointColumn(1, 0.0)
    assert domain["suction-side-displacement-thickness"] == FixedPointColumn(
        9, 0.0
    )
    assert domain["scaled-sound-pressure"] == FixedPointColumn(3)
    assert isinstance(domain["attack-angle"], PandasCategoricalColumn)
    assert not domain["attack-angle"].is_nullable
    domain.validate(data)


def test_amazon_domain_is_entirely_categorical(monkeypatch):
    data = pd.DataFrame({
        "ResourceApproved": _categorical(["No", "Yes"]),
        "RESOURCE": _categorical(["10", "20"]),
        "MGR_ID": _categorical(["100", "200"]),
    })
    monkeypatch.setattr(tabarena, "get_dataset", lambda dataset: data)

    domain = tabarena.get_domain("Amazon_employee_access")

    assert all(
        isinstance(column, PandasCategoricalColumn)
        for column in domain.columns.values()
    )
    assert all(not column.is_nullable for column in domain.columns.values())
    domain.validate(data)


def test_anneal_domain_preserves_categorical_marker_and_numeric_precision(
    monkeypatch,
):
    data = pd.DataFrame({
        "family": _categorical(["TN", "not_applicable"]),
        "carbon": pd.Series([0, 70], dtype=np.uint8),
        "hardness": pd.Series([0, 85], dtype=np.uint8),
        "strength": pd.Series([0, 700], dtype=np.int64),
        "thick": [0.240, 4.000],
        "width": [0.0, 1525.0],
        "len": pd.Series([0, 4880], dtype=np.int64),
        "classes": _categorical(["1", "U"]),
    })
    monkeypatch.setattr(tabarena, "get_dataset", lambda dataset: data)

    domain = tabarena.get_domain("anneal")

    assert domain["carbon"] == IntegerColumn(0)
    assert domain["hardness"] == IntegerColumn(0)
    assert domain["strength"] == IntegerColumn(0)
    assert domain["thick"] == FixedPointColumn(3, 0.0)
    assert domain["width"] == FixedPointColumn(1, 0.0)
    assert domain["len"] == IntegerColumn(0)
    assert list(domain["family"].values) == ["TN", "not_applicable"]
    domain.validate(data)


def test_fiat_domain_uses_physical_coordinate_bounds(monkeypatch):
    data = pd.DataFrame({
        "model": _categorical(["lounge", "sport"]),
        "engine_power": pd.Series([51, 77], dtype=np.uint8),
        "age_in_days": pd.Series([366, 4658], dtype=np.int64),
        "km": pd.Series([1232, 235000], dtype=np.int64),
        "previous_owners": pd.Series([1, 4], dtype=np.uint8),
        "lat": [36.855838775634766, 46.79561233520508],
        "lon": [7.2453999519348145, 18.36552047729492],
        "price": pd.Series([2500, 11100], dtype=np.int64),
    })
    monkeypatch.setattr(tabarena, "get_dataset", lambda dataset: data)

    domain = tabarena.get_domain("Another-Dataset-on-used-Fiat-500")

    for name in [
        "engine_power",
        "age_in_days",
        "km",
        "previous_owners",
        "price",
    ]:
        assert domain[name].lb == 0
        assert isinstance(domain[name], IntegerColumn)
    assert domain["lat"] == FloatingPointColumn(-90.0, 90.0)
    assert domain["lon"] == FloatingPointColumn(-180.0, 180.0)
    domain.validate(data)


def test_aps_domain_preserves_missingness_and_two_decimal_sensors(monkeypatch):
    data = pd.DataFrame({
        "AirPressureSystemFailure": _categorical(["neg", "pos"]),
        "aa_000": [0.0, np.nan],
        "ag_000": [2.0, 10.0],
        "bt_000": [0.01, np.nan],
        "ci_000": [0.04, 1.20],
        "cj_000": [0.96, 2.00],
        "ck_000": [1.04, 4.00],
        "ec_00": [0.02, np.nan],
    })
    monkeypatch.setattr(tabarena, "get_dataset", lambda dataset: data)

    domain = tabarena.get_domain("APSFailure")

    assert domain["aa_000"] == FixedPointColumn(0, 0.0, nullable=True)
    assert domain["ag_000"] == FixedPointColumn(0, 0.0, nullable=False)
    for name in tabarena._APS_TWO_DECIMAL_COLUMNS:
        assert domain[name].decimals == 2
    assert domain["bt_000"].is_nullable
    assert not domain["ci_000"].is_nullable
    domain.validate(data)


def test_get_domain_rejects_unresearched_datasets_without_downloading(monkeypatch):
    def fail_if_called(dataset):
        raise AssertionError("get_dataset should not have been called")

    monkeypatch.setattr(tabarena, "get_dataset", fail_if_called)

    with pytest.raises(NotImplementedError, match="bank-marketing"):
        tabarena.get_domain("bank-marketing")
