"""Data-set roles and the final-data guards (V4). Nothing here writes to the project's ledger or reads NHAMCS 2020-2022."""

import pandas as pd
import pytest

from opd.data import nhamcs
from opd.evaluation import datasets, ledger

H = "c" * 64


def test_the_v3_data_sets_and_choices_are_unchanged():
    assert datasets.DATASETS == ("real", "synthetic")
    assert {"synthetic_v2", "nhamcs2019", "nhamcs2020", "nhamcs2021", "nhamcs2022"} <= set(datasets.DATASETS_V4)
    with pytest.raises(ValueError, match="unknown data set"):
        datasets.load_dataset("nhamcs2023")
    with pytest.raises(ValueError, match="unknown stage"):
        datasets.load_dataset("synthetic_v2", stage="peek")


def test_synthetic_v2_roles_come_from_the_config():
    roles = datasets.synthetic_v2_roles()
    assert roles["tune_months"] == [1, 2, 3, 4, 5, 6] and roles["select_months"] == [7, 8, 9, 10]
    assert roles["final_test_months"] == [11, 12]


def test_synthetic_v2_development_view_has_no_final_months():
    frame, cfg = datasets.load_dataset("synthetic_v2")
    months = pd.to_datetime(frame["date"]).dt.month
    assert months.max() == 10 and months.min() == 1
    assert cfg["evaluation"]["final_test_month"] == 11 and cfg["evaluation"]["select_until_month"] == 10


def test_synthetic_v2_final_months_need_stage_final():
    for months in ([11], [12], [10, 11], [11, 12]):
        with pytest.raises(ledger.FinalAccessError):
            datasets.load_dataset("synthetic_v2", months=months)
    frame, _ = datasets.load_dataset("synthetic_v2", months=[7, 8])
    assert set(pd.to_datetime(frame["date"]).dt.month) == {7, 8}
    final, _ = datasets.load_dataset("synthetic_v2", stage="final")
    assert set(pd.to_datetime(final["date"]).dt.month) == set(range(1, 13))
    only, _ = datasets.load_dataset("synthetic_v2", stage="final", months=[11, 12])
    assert set(pd.to_datetime(only["date"]).dt.month) == {11, 12}


@pytest.mark.parametrize("name", ["nhamcs2020", "nhamcs2021", "nhamcs2022"])
def test_final_nhamcs_years_are_refused_before_any_file_is_opened(name, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a data file was opened")
    monkeypatch.setattr(nhamcs, "load_raw", forbidden)
    monkeypatch.setattr(nhamcs, "load_visits", forbidden)
    for stage in ("development", "final"):                      # no V4 protocol in the ledger yet
        with pytest.raises(ledger.FinalAccessError):
            datasets.load_dataset(name, stage=stage, ledger_root=tmp_path)
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    with pytest.raises(ledger.FinalAccessError, match="stage"):  # protocol logged, but stage is not final
        datasets.load_dataset(name, ledger_root=tmp_path)


def test_a_final_year_loads_only_with_stage_final_and_the_protocol_logged(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(nhamcs, "load_visits", lambda **kw: calls.append(kw) or pd.DataFrame({"x": [1]}))
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    frame, cfg = datasets.load_dataset("nhamcs2022", stage="final", ledger_root=tmp_path)
    assert len(frame) == 1 and calls == [{"year": 2022, "stage": "final", "ledger_root": tmp_path}]
    assert cfg["dataset"] == "nhamcs2022" and cfg["stage"] == "final"


def test_nhamcs2019_is_development_only(monkeypatch, tmp_path):
    monkeypatch.setattr(nhamcs, "load_visits", lambda **kw: pd.DataFrame({"x": [1]}))
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    with pytest.raises(ledger.FinalAccessError, match="development"):
        datasets.load_dataset("nhamcs2019", stage="final", ledger_root=tmp_path)
    frame, cfg = datasets.load_dataset("nhamcs2019", ledger_root=tmp_path)
    assert len(frame) == 1 and cfg["year"] == 2019


def test_the_project_ledger_is_not_used_when_a_temp_ledger_is_given(tmp_path):
    with pytest.raises(ledger.FinalAccessError):
        datasets.load_dataset("nhamcs2021", stage="final", ledger_root=tmp_path)
    assert ledger.read(tmp_path) == []
