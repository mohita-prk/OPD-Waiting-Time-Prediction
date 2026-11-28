"""V4 honest serving output (S3): exceedance probabilities, typed warnings and the patient-facing disclaimer.

The V3 profile must not change at all. Small synthetic models only (the session fixture ``deployed_model``)."""

import json
import shutil
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from helpers import SMALL_HGB, linear_frame
from sqlalchemy import inspect

from opd.config import load_config
from opd.features.engineering import build_features
from opd.interfaces import PREDICTION_LOG_COLUMNS
from opd.models.exceedance import ExceedanceModel, ExceedanceResult
from opd.registry import manifest as manifest_io
from opd.serving.pipeline import (
    PATIENT_DISCLAIMER,
    FeedbackError,
    ServingPipeline,
    model_is_stale,
    range_is_wide,
    typed_warnings,
)
from opd.serving.store import Store, parse_iso

REQUEST = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.0, "department": "General", "wing": "New Wing",
           "visit_date": None}
V3_KEYS = {"request_id", "estimate", "range", "median", "baseline_minutes", "drivers", "model_version", "model_kind",
           "status", "warnings"}
NOW = datetime(2026, 11, 28, 12, 0, 0, tzinfo=UTC)
SERVING = load_config(profile="v4")["serving"]


@pytest.fixture()
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 'e.db').as_posix()}")


def edit_manifest(directory, **changes):
    path = directory / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def model_dir(deployed_model, tmp_path, name, *, exceedance=False, **manifest_changes):
    """A copy of the champion; optionally with a small exceedance model listed in its manifest."""
    target = tmp_path / name
    shutil.copytree(deployed_model / "champion", target)
    if exceedance:
        frame = linear_frame()
        feats = build_features(frame)
        model = ExceedanceModel([60.0, 120.0], SMALL_HGB, use_calendar=False).fit_from_features(
            feats[:450], frame["wait_min"][:450], feats[450:], frame["wait_min"][450:],
            fit_ids=frame["record_id"][:450], cal_ids=frame["record_id"][450:])
        import joblib

        joblib.dump(model, target / "exceedance.joblib")
        manifest_changes.update(exceedance="exceedance.joblib",
                                exceedance_sha256=manifest_io.file_sha256(target / "exceedance.joblib"))
    if manifest_changes:
        edit_manifest(target, **manifest_changes)
    return target


def pipeline_for(store, directory, profile="v4", now=NOW):
    cfg = load_config(profile=profile)
    cfg["serving"]["cache_ttl_seconds"] = 0
    pipe = ServingPipeline(cfg, store, directory)
    pipe.load()
    pipe.clock = lambda: now
    return pipe


class FixedExceedance:
    """Stands in for the exceedance model: returns fixed probabilities (so a warning can be tested exactly at its threshold)."""

    def __init__(self, p60, p120):
        self.values = {"gt_60": p60, "gt_120": p120}

    def predict_from_features(self, features, low=None, high=None):
        frame = pd.DataFrame({k: [v] for k, v in self.values.items()})
        return ExceedanceResult(frame, frame)


# ------------------------------------------------------------------------------------------ each warning at its threshold
def codes(**overrides):
    base = {"exceedance": {"gt_60": 0.5, "gt_120": 0.05}, "low": 10.0, "high": 30.0, "calibration_path": "group",
            "created_at": "2026-11-28T00:00:00Z", "now": NOW, "gate_passed": True}
    base.update(overrides)
    return typed_warnings(SERVING, **base)


def test_the_constants_are_the_configured_ones():
    assert (SERVING["long_wait_probability_threshold"], SERVING["long_wait_threshold_minutes"], SERVING["wide_range_ratio"],
            SERVING["max_model_age_days"]) == (0.2, 120, 4.0, 90)


def test_nothing_fires_for_a_clean_prediction():
    assert codes() == []


@pytest.mark.parametrize("p120, fires", [(0.19999, False), (0.2, True), (0.200001, True), (0.0, False)])
def test_long_wait_likely_fires_exactly_at_the_probability_threshold(p120, fires):
    assert ("long_wait_likely" in codes(exceedance={"gt_60": 0.9, "gt_120": p120})) is fires


def test_long_wait_uses_the_120_minute_probability_not_the_60_minute_one():
    assert "long_wait_likely" not in codes(exceedance={"gt_60": 0.95, "gt_120": 0.1})


@pytest.mark.parametrize("low, high, fires", [(10.0, 39.99, False), (10.0, 40.0, True), (10.0, 41.0, True),
                                              (0.0, 3.99, False), (0.0, 4.0, True),     # low clipped to 1 minute
                                              (0.2, 4.0, True), (0.2, 3.9, False)])
def test_wide_range_fires_exactly_at_the_ratio_with_low_clipped_at_one(low, high, fires):
    assert range_is_wide(low, high, 4.0) is fires
    assert ("wide_range" in codes(low=low, high=high)) is fires


@pytest.mark.parametrize("age_seconds, fires", [(90 * 86400 - 1, False), (90 * 86400, False), (90 * 86400 + 1, True),
                                                (0, False)])
def test_stale_model_fires_when_older_than_the_maximum_age(age_seconds, fires):
    created = (NOW - timedelta(seconds=age_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert model_is_stale(created, NOW, 90) is fires
    assert ("stale_model" in codes(created_at=created)) is fires


@pytest.mark.parametrize("path, fires", [("pooled", True), ("group", False), ("fallback", False),
                                         ("fallback_uncalibrated", False), (None, False)])
def test_cold_start_unit_follows_the_pooled_calibration_path(path, fires):
    assert ("cold_start_unit" in codes(calibration_path=path)) is fires


@pytest.mark.parametrize("gate, fires", [(False, True), (True, False), (None, False)])
def test_unvalidated_model_fires_only_when_the_gate_is_recorded_as_failed(gate, fires):
    assert ("unvalidated_model" in codes(gate_passed=gate)) is fires


def test_exceedance_unavailable_replaces_the_long_wait_check():
    result = codes(exceedance=None)
    assert result == ["exceedance_unavailable"]


# ------------------------------------------------------------------------------------------ through the pipeline
def test_an_old_model_directory_has_no_exceedance_and_says_so(store, deployed_model):
    pipe = pipeline_for(store, deployed_model / "champion")          # the real test champion: no exceedance model
    assert pipe.exceedance is None
    result = pipe.predict(REQUEST, "req-e-0000001")
    assert result["exceedance"] is None and "exceedance_unavailable" in result["warnings"]
    assert "long_wait_likely" not in result["warnings"]               # never fabricated
    assert result["disclaimer"] == PATIENT_DISCLAIMER


def test_the_real_champion_directory_has_no_exceedance_model_either():
    from opd.config import project_root

    assert manifest_io.read_manifest(project_root() / "models" / "champion").exceedance is None


def test_a_model_directory_with_an_exceedance_model_serves_probabilities(store, deployed_model, tmp_path):
    pipe = pipeline_for(store, model_dir(deployed_model, tmp_path, "withexc", exceedance=True))
    assert pipe.exceedance is not None
    result = pipe.predict(REQUEST, "req-e-0000002")
    p = result["exceedance"]
    assert set(p) == {"gt_60", "gt_120"} and all(0.0 <= v <= 1.0 for v in p.values()) and p["gt_60"] >= p["gt_120"]
    assert "exceedance_unavailable" not in result["warnings"]
    low, high = result["range"]["low"], result["range"]["high"]
    if 60 <= low:
        assert p["gt_60"] >= 0.9
    if 120 >= high:
        assert p["gt_120"] <= 0.1


def test_long_wait_warning_through_the_pipeline_at_the_exact_probability(store, deployed_model, tmp_path):
    pipe = pipeline_for(store, model_dir(deployed_model, tmp_path, "fixed", exceedance=True))
    pipe.exceedance = FixedExceedance(0.5, 0.2)
    assert "long_wait_likely" in pipe.predict(REQUEST, "req-e-0000003")["warnings"]
    pipe.exceedance = FixedExceedance(0.5, 0.1999)
    assert "long_wait_likely" not in pipe.predict(REQUEST, "req-e-0000004")["warnings"]


def test_a_failing_exceedance_model_never_fails_the_prediction(store, deployed_model, tmp_path):
    pipe = pipeline_for(store, model_dir(deployed_model, tmp_path, "broken", exceedance=True))

    class Broken:
        def predict_from_features(self, *args, **kwargs):
            raise RuntimeError("boom")

    pipe.exceedance = Broken()
    result = pipe.predict(REQUEST, "req-e-0000005")
    assert result["exceedance"] is None and "exceedance_unavailable" in result["warnings"]


def test_a_corrupt_exceedance_file_leaves_exceedance_unavailable(store, deployed_model, tmp_path):
    directory = model_dir(deployed_model, tmp_path, "corrupt", exceedance=True)
    (directory / "exceedance.joblib").write_bytes(b"not the model")
    pipe = pipeline_for(store, directory)
    assert pipe.ready and pipe.exceedance is None
    assert "exceedance_unavailable" in pipe.predict(REQUEST, "req-e-0000006")["warnings"]


def test_stale_model_warning_through_the_manifest_created_at(store, deployed_model, tmp_path):
    created = NOW - timedelta(days=90)
    just_inside = model_dir(deployed_model, tmp_path, "fresh", created_at=created.strftime("%Y-%m-%dT%H:%M:%SZ"))
    assert "stale_model" not in pipeline_for(store, just_inside).predict(REQUEST, "req-e-0000007")["warnings"]
    older = model_dir(deployed_model, tmp_path, "stale", created_at=(created - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    assert "stale_model" in pipeline_for(store, older).predict(REQUEST, "req-e-0000008")["warnings"]


def test_unvalidated_model_warning_through_the_manifest(store, deployed_model, tmp_path):
    failed = model_dir(deployed_model, tmp_path, "failed", gate_passed=False)
    assert "unvalidated_model" in pipeline_for(store, failed).predict(REQUEST, "req-e-0000009")["warnings"]
    passed = model_dir(deployed_model, tmp_path, "passed", gate_passed=True)
    assert "unvalidated_model" not in pipeline_for(store, passed).predict(REQUEST, "req-e-0000010")["warnings"]


def test_cold_start_unit_warning_follows_the_s2_calibration_path(store, deployed_model):
    pipe = pipeline_for(store, deployed_model / "champion")
    result = pipe.predict(REQUEST, "req-e-0000011")
    assert result["calibration_path"] == "pooled" and "cold_start_unit" in result["warnings"]
    assert "calibration_path:pooled" in result["warnings"]            # the S2 note is kept


def test_wide_range_warning_through_the_pipeline(store, deployed_model):
    pipe = pipeline_for(store, deployed_model / "champion")
    result = pipe.predict(REQUEST, "req-e-0000012")
    stored = store.get_prediction("req-e-0000012")                    # the unrounded range that was shown
    assert ("wide_range" in result["warnings"]) is range_is_wide(stored["p10"], stored["p90"], 4.0)


# ------------------------------------------------------------------------------------------ V3 stays as it was
def test_v3_response_has_no_v4_field_and_no_v4_warning(store, deployed_model):
    pipe = pipeline_for(store, deployed_model / "champion", profile="v3")
    result = pipe.predict(REQUEST, "req-e3-000001")
    assert set(result) == V3_KEYS
    new = {"long_wait_likely", "wide_range", "stale_model", "cold_start_unit", "unvalidated_model", "exceedance_unavailable"}
    assert not new & set(result["warnings"])
    assert pipe.exceedance is None


def test_v3_never_loads_an_exceedance_model_even_if_the_directory_has_one(store, deployed_model, tmp_path):
    pipe = pipeline_for(store, model_dir(deployed_model, tmp_path, "v3withexc", exceedance=True), profile="v3")
    assert pipe.exceedance is None and set(pipe.predict(REQUEST, "req-e3-000002")) == V3_KEYS


def test_the_disclaimer_exists_only_in_v4(store, deployed_model):
    assert "disclaimer" not in pipeline_for(store, deployed_model / "champion", profile="v3").predict(REQUEST, "req-e3-000003")
    assert pipeline_for(store, deployed_model / "champion").predict(REQUEST, "req-e4-000001")["disclaimer"] == (
        "Estimate, not a guarantee. Urgent cases are seen first, so your wait can be longer.")


# ------------------------------------------------------------------------------------------ the log and the feedback path
def test_exceedance_and_warnings_go_into_the_logged_inputs_json_and_no_column_is_added(store, deployed_model, tmp_path):
    pipe = pipeline_for(store, model_dir(deployed_model, tmp_path, "logged", exceedance=True))
    result = pipe.predict(REQUEST, "req-e-0000020")
    stored = store.get_prediction("req-e-0000020")
    assert set(stored) == set(PREDICTION_LOG_COLUMNS)
    columns = {c["name"] for c in inspect(store.engine).get_columns("prediction_log")}
    assert columns == set(PREDICTION_LOG_COLUMNS)
    logged = json.loads(stored["inputs"])
    assert logged["v4_output"]["exceedance"] == result["exceedance"]
    assert set(logged["v4_output"]["exceedance_raw"]) == {"gt_60", "gt_120"}
    assert set(logged["v4_output"]["warnings"]) <= set(result["warnings"])
    assert logged["department"] == "General"      # the request fields are untouched


def test_v3_logged_inputs_carry_nothing_new(store, deployed_model):
    pipe = pipeline_for(store, deployed_model / "champion", profile="v3")
    pipe.predict(REQUEST, "req-e3-000010")
    assert "v4_output" not in json.loads(store.get_prediction("req-e3-000010")["inputs"])


def test_feedback_still_works_and_is_unchanged_with_an_exceedance_model(store, deployed_model, tmp_path):
    pipe = pipeline_for(store, model_dir(deployed_model, tmp_path, "fb", exceedance=True))
    pipe.predict(REQUEST, "req-e-0000030")
    created = parse_iso(store.get_prediction("req-e-0000030")["created_at"])
    pipe.clock = lambda: created + timedelta(minutes=40)
    answer = pipe.feedback("req-e-0000030", 35.0)
    assert set(answer) == {"request_id", "recorded", "error_minutes", "wing_correction_minutes"} and answer["recorded"]
    with pytest.raises(FeedbackError):                                                  # the V4 checks are still in force
        pipe.feedback("req-e-0000030", 35.0)
    assert np.isfinite(answer["error_minutes"])


def test_the_exceedance_model_is_hash_checked_when_loaded(deployed_model, tmp_path):
    directory = model_dir(deployed_model, tmp_path, "hash", exceedance=True)
    assert manifest_io.load_exceedance(directory) is not None
    edit_manifest(directory, exceedance_sha256="0" * 64)
    with pytest.raises(manifest_io.ModelIntegrityError):
        manifest_io.load_exceedance(directory)
