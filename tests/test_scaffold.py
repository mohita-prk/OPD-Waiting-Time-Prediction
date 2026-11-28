"""Scaffold tests (Harsh, phase 1): config merging, contracts and the stand-in model."""

import pandas as pd
import pytest

from opd.config import load_config, project_root
from opd.interfaces import (
    PREDICTION_LOG_COLUMNS,
    QUANTILE_COLUMNS,
    Manifest,
    QuantileModel,
)
from opd.standins import ConstantSpreadModel


def test_config_merges_three_files_without_overlap():
    cfg = load_config()
    for key in ("paths", "cleaning", "model", "registry", "serving", "gates"):
        assert key in cfg
    assert cfg["serving"]["alpha"] == 0.2


def test_config_rejects_a_key_defined_twice(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "data.yaml").write_text("shared: 1\n")
    (tmp_path / "config" / "model.yaml").write_text("shared: 2\n")
    (tmp_path / "config" / "serving.yaml").write_text("x: 1\n")
    with pytest.raises(ValueError, match="more than one file"):
        load_config(tmp_path)


def test_project_root_contains_config():
    assert (project_root() / "config" / "data.yaml").is_file()


def test_manifest_round_trip():
    manifest = Manifest(
        version="2.0.0",
        kind="hybrid",
        created_at="2026-11-26T00:00:00Z",
        artifact="model.joblib",
        artifact_sha256="abc",
        data_sha256="def",
        metrics={"mae": 5.0},
    )
    assert Manifest.from_json(manifest.to_json()) == manifest


def test_prediction_log_contract_has_core_columns():
    for column in ("request_id", "inputs", "p10", "p50", "p90", "model_version"):
        assert column in PREDICTION_LOG_COLUMNS


def test_standin_model_satisfies_the_protocol_and_is_positive(synthetic_frame):
    model = ConstantSpreadModel().fit(synthetic_frame, synthetic_frame["wait_min"])
    assert isinstance(model, QuantileModel)
    out = model.predict_quantiles(synthetic_frame)
    assert list(out.columns) == list(QUANTILE_COLUMNS)
    assert (out > 0).all().all()
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()


def test_standin_handles_missing_consult_and_zero_patients():
    frame = pd.DataFrame(
        {"patients_ahead": [0], "doctors_on_duty": [0], "avg_consult_min": [float("nan")]}
    )
    out = ConstantSpreadModel().predict_quantiles(frame)
    assert out["p50"].iloc[0] > 0
