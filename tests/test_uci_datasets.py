from pathlib import Path

import pytest

from dicer.datasets import uci


class FakeUnzip:
    def __init__(self, members):
        self.members = members


class FakePooch:
    Unzip = FakeUnzip

    def __init__(self, extracted=()):
        self.extracted = extracted
        self.retrieve_args = None

    def os_cache(self, application):
        assert application == "dicerpy"
        return "/platform/cache/dicerpy"

    def retrieve(self, **kwargs):
        self.retrieve_args = kwargs
        return self.extracted


def test_get_source_accepts_name_alias_and_uci_id():
    source = uci.get_source("anneal")

    assert uci.get_source("Annealing") is source
    assert uci.get_source(3) is source
    assert uci.get_source("aps-failure").uci_id == 421
    assert uci.get_source("airfoil self noise").uci_id == 291


def test_get_source_rejects_unknown_dataset():
    with pytest.raises(KeyError, match="Unknown UCI dataset"):
        uci.get_source("not-a-dataset")
    with pytest.raises(KeyError, match="Unknown UCI dataset ID"):
        uci.get_source(999999)


def test_get_cache_dir_uses_environment_override(monkeypatch, tmp_path):
    monkeypatch.setenv("DICERPY_DATA_DIR", str(tmp_path))

    assert uci.get_cache_dir() == tmp_path / "uci"


def test_get_cache_dir_uses_platform_cache(monkeypatch):
    fake = FakePooch()
    monkeypatch.delenv("DICERPY_DATA_DIR", raising=False)
    monkeypatch.setattr(uci, "_require_pooch", lambda: fake)

    assert uci.get_cache_dir() == Path("/platform/cache/dicerpy/uci")


def test_fetch_dataset_uses_registered_hash_members_and_cache(monkeypatch, tmp_path):
    expected = (
        tmp_path / "anneal.data",
        tmp_path / "anneal.names",
        tmp_path / "anneal.test",
    )
    # Pooch follows archive order, which need not match registry order.
    fake = FakePooch(extracted=tuple(map(str, reversed(expected))))
    monkeypatch.setattr(uci, "_require_pooch", lambda: fake)

    result = uci.fetch_dataset("annealing", cache_dir=tmp_path, progressbar=True)

    source = uci.datasets["anneal"]
    assert result == expected
    assert fake.retrieve_args["url"] == source.url
    assert fake.retrieve_args["known_hash"] == f"sha256:{source.sha256}"
    assert fake.retrieve_args["fname"] == source.archive_name
    assert fake.retrieve_args["path"] == tmp_path
    assert fake.retrieve_args["processor"].members == list(source.members)
    assert fake.retrieve_args["downloader"] is None
    assert fake.retrieve_args["progressbar"] is True


def test_fetch_dataset_offline_disables_network(monkeypatch, tmp_path):
    fake = FakePooch(extracted=(str(tmp_path / "airfoil_self_noise.dat"),))
    monkeypatch.setattr(uci, "_require_pooch", lambda: fake)

    uci.fetch_dataset(291, cache_dir=tmp_path, offline=True)

    assert fake.retrieve_args["downloader"] is uci._offline_downloader


def test_offline_downloader_reports_cache_miss():
    with pytest.raises(RuntimeError, match="offline=True"):
        uci._offline_downloader("https://example.test/data.zip", None, None)


def test_extracted_member_mismatch_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="anneal.test"):
        uci._order_extracted_members(
            [str(tmp_path / "anneal.data")],
            ("anneal.data", "anneal.test"),
        )
