"""``prepare`` under the V4 profile, on tiny hand-made files in a temporary project root."""

import hashlib
import json
import shutil

import pandas as pd
import pytest
from helpers import make_synthetic_frame

from opd.cli.prepare import frame_sha256, prepare
from opd.config import project_root


@pytest.fixture()
def root(tmp_path, monkeypatch):
    shutil.copytree(project_root() / "config", tmp_path / "config")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    frame = make_synthetic_frame(n=60, seed=3)
    frame["lab_tests_pending"] = (frame["lab_tests_pending"] % 7).astype(float)
    frame.loc[5, "wait_min"] = 1500.0          # out of range: quarantined, not divided
    frame.loc[6, "wait_min"] = 300.0           # in range: kept as it is
    frame.loc[7, "distance_km"] = 150.0        # implausible: quarantined, not divided
    frame.iloc[:40].to_csv(processed / "train_cleaned.csv", index=False)
    frame.iloc[40:].to_csv(processed / "later_cleaned.csv", index=False)
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    holdout = make_synthetic_frame(n=20, seed=4).drop(columns="wait_min")
    holdout["record_id"] = [f"H{i:03d}" for i in range(20)]
    holdout.loc[2, "distance_km"] = 400.0
    holdout.loc[9, "avg_consult_min"] = -999.0   # sentinel: set to missing and listed with a reason code
    holdout.to_csv(raw / "holdout_features.csv", index=False)
    monkeypatch.setenv("OPD_PROFILE", "v4")
    return tmp_path


def test_v4_prepare_flags_instead_of_fixing_and_writes_reason_codes(root):
    report = prepare(root)
    out = root / "data" / "v2_v4"
    assert report["profile"] == "v4" and report["quarantine_rows"] == 3
    labelled = pd.read_csv(out / "labelled.csv")
    assert 300.0 in labelled["wait_min"].tolist()                     # 300 minutes is kept
    assert 1500.0 not in labelled["wait_min"].tolist() and 0.15 not in labelled["distance_km"].tolist()
    assert labelled["distance_km"].max() < 100 and len(labelled) == 58
    quarantine = pd.read_csv(out / "quarantine.csv")
    assert sorted(zip(quarantine["source"], quarantine["original_value"], quarantine["reason_code"], strict=True)) == [
        ("holdout", 400.0, "distance_implausible"), ("labelled", 150.0, "distance_implausible"),
        ("labelled", 1500.0, "target_out_of_range")]
    changes = pd.read_csv(out / "value_changes.csv")
    assert set(changes["reason_code"]) == {"sentinel_value"} and len(changes) == 1
    assert json.loads((out / "prepare_report.json").read_text())["quarantine_by_reason"] == {
        "distance_implausible": 2, "target_out_of_range": 1}
    assert not (root / "data" / "v2").exists()                        # the V3 output folder is never touched


def test_v4_prepare_still_stops_on_structural_problems(root):
    path = root / "data" / "processed" / "train_cleaned.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "wing"] = "Basement"
    frame.to_csv(path, index=False)
    from opd.data.validation import DataValidationError

    with pytest.raises(DataValidationError):
        prepare(root)


def test_frame_hash_does_not_depend_on_the_operating_system():
    """Registered data hashes were made on Windows (CRLF); the same frame must give the same hash on Linux CI."""
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    expected = hashlib.sha256(b"a,b\r\n1,x\r\n2,y\r\n").hexdigest()
    assert frame_sha256(frame) == expected
