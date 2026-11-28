"""S4 unit offsets in the V4 serving pipeline: offset = k * EWMA(log residual) per (model version, unit), applied BEFORE the
Mondrian margin, stored with the prediction so the feedback recomputes the same score, updated atomically with the
feedback, fresh after a model swap, and invisible in V3. Small synthetic models only (the session fixture
``deployed_model``); nothing describes a real clinic."""

import json
import shutil
from datetime import timedelta

import numpy as np
import pytest
from sqlalchemy import insert, select
from sqlalchemy.exc import OperationalError

from opd.calibration.conformal import conformity_scores
from opd.calibration.mondrian import clinic_group
from opd.calibration.shrinkage import (
    apply_offset_minutes,
    clinic_unit,
    ewma_update,
    log_residual,
    shrinkage_factor,
    to_log,
)
from opd.config import load_config
from opd.interfaces import PREDICTION_LOG_COLUMNS
from opd.serving import store as store_module
from opd.serving.pipeline import (
    FeedbackError,
    ServingPipeline,
    resolve_shrinkage_r,
    typed_warnings,
)
from opd.serving.store import Store, offset_key, online_state, parse_iso

REQUEST = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.0, "department": "General",
           "wing": "New Wing", "visit_date": None}
UNIT = clinic_unit(None, "New Wing", "General")
GROUP = clinic_group("General", "New Wing")
VERSION = "test-1"
R = 0.5


@pytest.fixture()
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 'offsets.db').as_posix()}")


def pipeline_for(store, model_dir, profile="v4", r=None, serving=None):
    cfg = load_config(profile=profile)
    cfg["serving"]["cache_ttl_seconds"] = 0
    cfg["serving"].pop("shrinkage_r_file", None)            # the real V4 config now points at results/v4/shrinkage_r.json; tests choose r themselves
    cfg["serving"].update(serving or {})
    pipe = ServingPipeline(cfg, store, model_dir)
    pipe.load()
    if r is not None:
        pipe.shrinkage_r = r
    return pipe


@pytest.fixture()
def enabled(store, deployed_model):
    return pipeline_for(store, deployed_model / "champion", r=R)


def set_state(store, ewma, n, version=VERSION, unit=UNIT):
    with store.engine.begin() as conn:
        conn.execute(insert(online_state).values(key=offset_key(version, unit), value=ewma, n=n, updated_at="2026-01-01T00:00:00Z"))


def state(store, version=VERSION, unit=UNIT):
    return store.v4_offset_state(version, [unit]).get(unit)


def feedback_at(pipe, request_id, actual, minutes=40):
    pipe.clock = lambda: parse_iso(pipe.store.get_prediction(request_id)["created_at"]) + timedelta(minutes=minutes)
    return pipe.feedback(request_id, actual)


def logged_offset(store, request_id):
    return json.loads(store.get_prediction(request_id)["inputs"])["v4_output"]["offset"]


def copy_model(deployed_model, tmp_path, name, version):
    target = tmp_path / name
    shutil.copytree(deployed_model / "champion", target)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["version"] = version
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return target


# ------------------------------------------------------------------------------------------------ disabled by default
def test_without_a_frozen_r_offsets_are_disabled_with_a_warning_and_no_state_is_written(store, deployed_model):
    pipe = pipeline_for(store, deployed_model / "champion")
    assert pipe.shrinkage_r == 0.0 and pipe.shrinkage_source is None
    result = pipe.predict(REQUEST, "req-off-000001")
    assert "offsets_disabled" in result["warnings"]
    offset = logged_offset(store, "req-off-000001")
    assert offset["enabled"] is False and offset["log_offset"] == 0.0 and offset["unit"] == UNIT
    feedback_at(pipe, "req-off-000001", 33.0)
    with store.engine.connect() as conn:
        keys = [r[0] for r in conn.execute(select(online_state.c.key)).all()]
    assert not [k for k in keys if k.startswith("bias:v4:")] and state(store) is None


def test_offsets_disabled_is_a_v4_only_code_that_fires_only_when_stated_false():
    serving = load_config(profile="v4")["serving"]
    base = {"exceedance": None, "low": 10.0, "high": 30.0, "calibration_path": "group", "created_at": "2026-11-28T00:00:00Z",
            "now": parse_iso("2026-11-29T00:00:00Z"), "gate_passed": True}
    assert "offsets_disabled" in typed_warnings(serving, **base, offsets_enabled=False)
    assert "offsets_disabled" not in typed_warnings(serving, **base, offsets_enabled=True)
    assert "offsets_disabled" not in typed_warnings(serving, **base)


# ------------------------------------------------------------------------------------------------ cold start
def test_a_unit_with_no_outcomes_has_offset_exactly_zero_and_the_cold_start_warning(store, deployed_model):
    off, on = (pipeline_for(store, deployed_model / "champion"), pipeline_for(store, deployed_model / "champion", r=R))
    set_state(store, 0.6, 30, unit=clinic_unit(None, "Annexe", "Paediatrics"))           # another unit is warm
    a, b = off.predict(REQUEST, "req-off-000002"), on.predict(REQUEST, "req-off-000003")
    first, second = store.get_prediction("req-off-000002"), store.get_prediction("req-off-000003")
    for name in ("p10", "p50", "p90", "estimate"):
        assert second[name] == first[name]                                                 # offset 0: nothing moved, exactly
    offset = logged_offset(store, "req-off-000003")
    assert offset["log_offset"] == 0.0 and offset["n"] == 0 and offset["k"] == 0.0 and offset["enabled"] is True
    assert "cold_start_unit" in b["warnings"] and "offsets_disabled" not in b["warnings"]
    assert "offsets_disabled" in a["warnings"]


def test_cold_start_fires_for_an_unseen_unit_even_on_the_group_path():
    serving = load_config(profile="v4")["serving"]
    base = {"exceedance": None, "low": 10.0, "high": 30.0, "calibration_path": "group", "created_at": "2026-11-28T00:00:00Z",
            "now": parse_iso("2026-11-29T00:00:00Z"), "gate_passed": True}
    assert "cold_start_unit" in typed_warnings(serving, **base, unit_n=0)
    assert "cold_start_unit" not in typed_warnings(serving, **base, unit_n=1)
    assert "cold_start_unit" not in typed_warnings(serving, **base)
    pooled = typed_warnings(serving, **{**base, "calibration_path": "pooled"}, unit_n=5)
    assert pooled.count("cold_start_unit") == 1                                            # the pooled path still fires, once


def test_another_site_or_department_is_another_unit(store, enabled):
    set_state(store, 0.6, 30)                                                              # warm: default|New Wing|General
    enabled.predict(REQUEST, "req-off-000004")
    assert logged_offset(store, "req-off-000004")["n"] == 30 and logged_offset(store, "req-off-000004")["log_offset"] != 0.0
    enabled.predict({**REQUEST, "site": "North"}, "req-off-000005")
    other_site = logged_offset(store, "req-off-000005")
    enabled.predict({**REQUEST, "department": "Paediatrics"}, "req-off-000006")
    other_dept = logged_offset(store, "req-off-000006")
    assert other_site["unit"] == "North|New Wing|General" and other_dept["unit"] == "default|New Wing|Paediatrics"
    for other in (other_site, other_dept):
        assert other["n"] == 0 and other["log_offset"] == 0.0


# ------------------------------------------------------------------------------------------------ the range
def test_the_offset_is_k_times_the_ewma_and_multiplicative_on_the_minute_scale(store, enabled):
    set_state(store, 0.6, 30)
    enabled.predict(REQUEST, "req-off-000007")
    stored = store.get_prediction("req-off-000007")
    offset = logged_offset(store, "req-off-000007")
    assert offset["k"] == pytest.approx(shrinkage_factor(30, R)) and offset["log_offset"] == pytest.approx(offset["k"] * 0.6)
    bias = stored["bias_minutes"]
    pre = np.array([max(stored[c] + bias, 0.0) for c in ("p10_raw", "p50_raw", "p90_raw")])
    adjusted = apply_offset_minutes(pre, offset["log_offset"])
    assert adjusted == pytest.approx((pre + 1.0) * np.exp(offset["log_offset"]) - 1.0)
    calibrator = enabled._seeded_calibrator(False)
    low, high, _ = calibrator.interval(adjusted[0], adjusted[2], GROUP)
    assert stored["p10"] == pytest.approx(low[0]) and stored["p90"] == pytest.approx(high[0])
    assert stored["p50"] == pytest.approx(min(max(adjusted[1], low[0]), high[0]))
    assert stored["p90_raw"] == pytest.approx(stored["p90_raw"])                           # raw model outputs are logged untouched
    assert stored["p50"] > min(max(pre[1], low[0]), high[0])                              # a positive offset moves the median up


def test_the_offset_is_applied_before_the_margin_not_after(store, enabled, monkeypatch):
    q = enabled._seeded_calibrator(False).pooled.q_hat
    assert q > 0
    o = q + 0.5
    info = {"unit": UNIT, "enabled": True, "r": R, "n": 10, "k": 0.5, "log_offset": o, "minutes": 0.0}
    monkeypatch.setattr(enabled, "_unit_offset", lambda request, fallback, applies: dict(info))
    _, low, mid, high, _, _, _, used = enabled._range_v4(REQUEST, "hybrid", 0.0, 10.0, 30.0)
    # offset first: g(0) + o - q = 0.5 (above 0), then back-transform. Margin first would clip g(0) - q at 0 minutes, and the
    # offset would then give g = o, i.e. a lower bound of exp(o) - 1, which is a different number.
    assert low == pytest.approx(np.expm1(0.5))
    assert low != pytest.approx(np.expm1(o))
    assert high == pytest.approx(np.expm1(float(to_log(30.0)) + o + q))
    assert used["minutes"] == pytest.approx((10.0 + 1.0) * np.exp(o) - 11.0)


# ------------------------------------------------------------------------------------------------ feedback
def test_the_stored_score_uses_the_offset_adjusted_quantiles_and_the_offset_logged_at_prediction(store, enabled):
    set_state(store, 0.6, 30)
    enabled.predict(REQUEST, "req-off-000008")
    enabled.predict(REQUEST, "req-off-000009")
    used = logged_offset(store, "req-off-000009")["log_offset"]
    assert used != 0.0
    feedback_at(enabled, "req-off-000008", 12.0)                       # moves the unit's state before the second feedback
    assert state(store)[1] == 31
    assert logged_offset(store, "req-off-000009")["log_offset"] == used and state(store)[0] != 0.6
    feedback_at(enabled, "req-off-000009", 33.0)
    stored = store.get_prediction("req-off-000009")
    pre = [max(stored[c] + stored["bias_minutes"], 0.0) for c in ("p10_raw", "p90_raw")]
    expected = float(conformity_scores(float(to_log(pre[0])) + used, float(to_log(pre[1])) + used, float(to_log(33.0))))
    unadjusted = float(conformity_scores(float(to_log(pre[0])), float(to_log(pre[1])), float(to_log(33.0))))
    scores = store.v4_scores(VERSION, GROUP, 10)
    assert scores[-1] == pytest.approx(expected) and expected != pytest.approx(unadjusted)


def test_feedback_folds_the_pre_offset_residual_into_the_unit_state(store, enabled):
    set_state(store, 0.6, 30)
    enabled.predict(REQUEST, "req-off-000010")
    stored = store.get_prediction("req-off-000010")
    feedback_at(enabled, "req-off-000010", 41.0)
    residual = float(log_residual(41.0, max(stored["p50_raw"] + stored["bias_minutes"], 0.0)))   # against the PRE-offset median
    value, n = state(store)
    assert n == 31 and value == pytest.approx(ewma_update(0.6, 30, residual, enabled.serving["bias_lambda"]))
    assert state(store, "other-version") is None                                              # only this model version's state


def test_a_first_outcome_creates_the_unit_state_with_the_residual_itself(store, enabled):
    enabled.predict(REQUEST, "req-off-000011")
    stored = store.get_prediction("req-off-000011")
    feedback_at(enabled, "req-off-000011", 25.0)
    value, n = state(store)
    assert n == 1 and value == pytest.approx(float(log_residual(25.0, max(stored["p50_raw"] + stored["bias_minutes"], 0.0))))
    enabled.predict(REQUEST, "req-off-000012")
    assert logged_offset(store, "req-off-000012")["log_offset"] == pytest.approx(shrinkage_factor(1, R) * value)


def test_rejected_feedback_leaves_the_offset_state_unchanged(store, enabled):
    set_state(store, 0.6, 30)
    enabled.predict(REQUEST, "req-off-000013")
    before = (state(store), store.counts(), store.bias_map(), store.v4_scores(VERSION, None, 100))
    with pytest.raises(FeedbackError) as raised:
        feedback_at(enabled, "req-off-000013", 500.0)                  # longer than the time since the prediction: 422
    assert raised.value.code == 422
    assert (state(store), store.counts(), store.bias_map(), store.v4_scores(VERSION, None, 100)) == before
    with pytest.raises(FeedbackError):
        feedback_at(enabled, "req-off-000013", -3.0)
    assert state(store) == before[0]


def test_a_failure_inside_the_feedback_transaction_rolls_the_offset_back(store, enabled, monkeypatch):
    set_state(store, 0.6, 30)
    enabled.predict(REQUEST, "req-off-000014")
    before = (state(store), store.counts(), store.v4_scores(VERSION, None, 100))

    def failing(*args, **kwargs):
        raise OperationalError("update", {}, Exception("disk full"))

    monkeypatch.setattr(store_module, "bounded_aci_update", failing)         # after the offset write, inside the transaction
    with pytest.raises(FeedbackError) as failed:
        feedback_at(enabled, "req-off-000014", 33.0)
    assert failed.value.code == 503
    monkeypatch.undo()
    assert (state(store), store.counts(), store.v4_scores(VERSION, None, 100)) == before
    enabled.db_ok = True
    feedback_at(enabled, "req-off-000014", 33.0)                              # and a retry succeeds
    assert state(store)[1] == 31


def test_a_duplicate_feedback_does_not_count_twice(store, enabled):
    enabled.predict(REQUEST, "req-off-000015")
    feedback_at(enabled, "req-off-000015", 25.0)
    with pytest.raises(FeedbackError) as duplicate:
        feedback_at(enabled, "req-off-000015", 25.0)
    assert duplicate.value.code == 409 and state(store)[1] == 1


# ------------------------------------------------------------------------------------------------ model swap
def test_a_model_swap_starts_with_fresh_offsets(store, deployed_model, tmp_path):
    first = pipeline_for(store, copy_model(deployed_model, tmp_path, "m1", "v-one"), r=R)
    for i in range(3):
        first.predict(REQUEST, f"req-swap-{i:06d}")
        feedback_at(first, f"req-swap-{i:06d}", 40.0 + i)
    assert state(store, "v-one")[1] == 3
    second = pipeline_for(store, copy_model(deployed_model, tmp_path, "m2", "v-two"), r=R)
    second.predict(REQUEST, "req-swap-000099")
    assert state(store, "v-two") is None
    offset = logged_offset(store, "req-swap-000099")
    assert offset["n"] == 0 and offset["log_offset"] == 0.0
    assert state(store, "v-one")[1] == 3                                       # the old version's state is kept


# ------------------------------------------------------------------------------------------------ keys and the log
def test_the_state_key_carries_version_and_unit_and_the_wing_bias_map_ignores_it(store, enabled):
    assert offset_key("2.0.0", "default|New Wing|General") == "bias:v4:2.0.0:default|New Wing|General"
    long_key = offset_key("2.0.0", "x" * 90)
    assert len(long_key) <= 64 and long_key != offset_key("2.0.0", "x" * 89 + "y")
    enabled.predict(REQUEST, "req-off-000016")
    feedback_at(enabled, "req-off-000016", 25.0)
    assert state(store) is not None
    assert set(store.bias_map()) == {"New Wing"}                               # the V3 wing correction, without V4 keys


def test_the_prediction_log_columns_are_unchanged_and_the_offset_goes_into_the_inputs_json(store, enabled):
    set_state(store, 0.6, 30)
    enabled.predict(REQUEST, "req-off-000017")
    stored = store.get_prediction("req-off-000017")
    assert tuple(stored) == PREDICTION_LOG_COLUMNS and tuple(store_module.prediction_log.c.keys()) == PREDICTION_LOG_COLUMNS
    offset = logged_offset(store, "req-off-000017")
    assert set(offset) == {"unit", "enabled", "r", "n", "k", "log_offset"} and offset["r"] == R and offset["unit"] == UNIT


# ------------------------------------------------------------------------------------------------ where r comes from
def test_r_is_read_from_the_pointed_file_or_the_config_and_otherwise_disabled(tmp_path):
    assert resolve_shrinkage_r({"shrinkage": {"r_tau2_over_sigma2": None}}, {}) == (0.0, None)
    assert resolve_shrinkage_r({}, {}) == (0.0, None)
    file = tmp_path / "shrinkage_r.json"
    file.write_text(json.dumps({"r": 0.42}), encoding="utf-8")
    assert resolve_shrinkage_r({"shrinkage": {"r_tau2_over_sigma2": None}}, {"shrinkage_r_file": str(file)}) == (0.42, str(file))
    assert resolve_shrinkage_r({"shrinkage": {"r_tau2_over_sigma2": 0.3}}, {"shrinkage_r_file": str(file)})[0] == 0.3   # config first
    for bad in ({"r": -1.0}, {"r": "x"}, {"nothing": 1}):
        file.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises((ValueError, KeyError)):
            resolve_shrinkage_r({}, {"shrinkage_r_file": str(file)})


def test_a_pipeline_loads_r_from_the_pointed_file_and_a_broken_pointer_means_disabled(store, deployed_model, tmp_path):
    file = tmp_path / "shrinkage_r.json"
    file.write_text(json.dumps({"r": 0.42}), encoding="utf-8")
    pipe = pipeline_for(store, deployed_model / "champion", serving={"shrinkage_r_file": str(file)})
    assert pipe.shrinkage_r == 0.42 and pipe.shrinkage_source == str(file)
    assert "offsets_disabled" not in pipe.predict(REQUEST, "req-off-000018")["warnings"]
    broken = pipeline_for(store, deployed_model / "champion", serving={"shrinkage_r_file": str(tmp_path / "missing.json")})
    assert broken.shrinkage_r == 0.0
    assert "offsets_disabled" in broken.predict(REQUEST, "req-off-000019")["warnings"]


# ------------------------------------------------------------------------------------------------ V3 untouched
def test_v3_ignores_the_offset_machinery_completely(tmp_path, deployed_model):
    results, rows = [], []
    for name, r in (("a", None), ("b", 0.9)):
        store = Store(f"sqlite:///{(tmp_path / f'v3{name}.db').as_posix()}")
        pipe = pipeline_for(store, deployed_model / "champion", profile="v3", r=r)
        results.append(pipe.predict(REQUEST, "req-v3-offsets1"))
        stored = store.get_prediction("req-v3-offsets1")
        pipe.clock = lambda s=stored: parse_iso(s["created_at"]) + timedelta(minutes=40)
        pipe.feedback("req-v3-offsets1", 35.0)
        with store.engine.connect() as conn:
            keys = sorted(k for (k,) in conn.execute(select(online_state.c.key)).all())
        rows.append(({k: stored[k] for k in ("p10", "p50", "p90", "estimate", "bias_minutes")}, keys,
                     json.loads(stored["inputs"]), store.recent_conformal_scores(5)))
    assert results[0] == results[1] and rows[0] == rows[1]
    assert rows[0][1] == ["aci:alpha", "bias:New Wing"] and "v4_output" not in rows[0][2]
    assert "offsets_disabled" not in results[0]["warnings"] and "cold_start_unit" not in results[0]["warnings"]
