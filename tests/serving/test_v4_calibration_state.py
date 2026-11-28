"""V4 calibration state (S2): version-keyed scores and ACI, atomic feedback, the fallback GLM's own calibration, and V3
left exactly as it was. Small synthetic models only (the session fixture ``deployed_model``)."""

import json
import shutil
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from opd.calibration.combine import combine
from opd.calibration.conformal import ConformalCQR, conformity_scores
from opd.calibration.mondrian import POOLED_GROUP, LogCQR, clinic_group
from opd.config import load_config
from opd.serving import store as store_module
from opd.serving.pipeline import FeedbackError, ServingPipeline
from opd.serving.store import (
    Store,
    aci_hits_key,
    aci_key,
    conformal_scores,
    conformal_scores_v4,
    online_state,
    parse_iso,
)

REQUEST = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.0, "department": "General",
           "wing": "New Wing", "visit_date": None}
GROUP = clinic_group("General", "New Wing")
VERSION = "test-1"                                     # the version tests/helpers.build_model_dir writes


@pytest.fixture()
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 'v4.db').as_posix()}")


def pipeline_for(store, model_dir, profile="v4"):
    cfg = load_config(profile=profile)
    cfg["serving"]["cache_ttl_seconds"] = 0
    pipe = ServingPipeline(cfg, store, model_dir)
    pipe.load()
    return pipe


@pytest.fixture()
def v4(store, deployed_model):
    return pipeline_for(store, deployed_model / "champion")


def copy_model(deployed_model, tmp_path, name, *, version=None, corrupt=False, fallback_calibration=None):
    """A copy of the champion directory: optionally another version string, a broken main model (degraded mode) and a
    fallback calibration file (calibration_fallback.csv built from the calibration set, deliberately much wider)."""
    target = tmp_path / name
    shutil.copytree(deployed_model / "champion", target)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    if version:
        manifest["version"] = version
    if fallback_calibration is not None:
        fallback_calibration.to_csv(target / "calibration_fallback.csv", index=False)
        manifest["fallback_calibration"] = "calibration_fallback.csv"
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if corrupt:
        with (target / "model.joblib").open("ab") as handle:
            handle.write(b"corruption")
    return target


def feedback_at(pipe, request_id, actual, minutes=40):
    created = parse_iso(pipe.store.get_prediction(request_id)["created_at"])
    pipe.clock = lambda: created + timedelta(minutes=minutes)
    return pipe.feedback(request_id, actual)


def rows(store, table):
    with store.engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(table)).scalar())


def state_row(store, key):
    with store.engine.connect() as conn:
        return conn.execute(select(online_state.c.value, online_state.c.n).where(online_state.c.key == key)).first()


def v4_payload(version, group, score, *, missed=False, level=None):
    return {"model_version": version, "group": group, "score": score,
            "aci": {"group": level or group, "alpha": 0.2, "gamma": 0.05, "missed": missed,
                    "alpha_t_min": 0.02, "alpha_t_max": 0.5}}


def put_feedback(store, i, version, group, score, **kwargs):
    store.record_feedback(f"req-{version}-{i:06d}", 30.0, wing="New Wing", error=1.0, lam=0.1, cap=60.0,
                          score=score, v4=v4_payload(version, group, score, **kwargs))


# --------------------------------------------------------------------------------------------- store: new tables only
def test_the_new_table_exists_and_the_prediction_log_contract_is_untouched(store):
    assert set(conformal_scores_v4.c.keys()) == {"id", "request_id", "model_version", "grp", "score", "created_at"}
    from opd.interfaces import PREDICTION_LOG_COLUMNS

    assert tuple(store_module.prediction_log.c.keys()) == PREDICTION_LOG_COLUMNS
    assert rows(store, conformal_scores_v4) == 0


def test_state_keys_carry_the_model_version_and_fit_the_key_column():
    assert aci_key("2.0.0", "General|New Wing") == "aci:2.0.0:General|New Wing"
    assert aci_key("2.0.0", "A") != aci_key("2.1.0", "A") and aci_key("2.0.0", "A") != "aci:alpha"
    assert aci_hits_key("2.0.0", "A") != aci_key("2.0.0", "A")
    long_a, long_b = "x" * 70 + "a", "x" * 70 + "b"
    key_a, key_b = aci_key("2.0.0", long_a), aci_key("2.0.0", long_b)
    assert len(key_a) <= 64 and len(key_b) <= 64 and key_a != key_b


def test_v4_feedback_writes_score_and_aci_state_for_that_version_only(store):
    put_feedback(store, 1, "A", "g1", 0.3, missed=True)
    assert store.v4_scores("A", None, 10) == [0.3] and store.v4_scores("A", "g1", 10) == [0.3]
    assert store.v4_scores("B", None, 10) == [] and store.v4_groups("B") == []
    assert store.v4_alpha_state("A", ["g1"], 0.2)["g1"] == pytest.approx(0.2 + 0.05 * (0.2 - 1.0))
    assert store.v4_alpha_state("B", ["g1"], 0.2)["g1"] == 0.2                    # a different version starts fresh
    assert store.v4_group_count("A", "g1") == 1 and store.v4_group_count("B", "g1") == 0
    assert store.alpha_state(0.2) == 0.2                                           # V3's version-less state untouched


def test_bound_hits_are_counted_in_the_state_and_alpha_t_stays_in_bounds(store):
    for i in range(30):
        put_feedback(store, i, "A", "g1", 0.1, missed=True, level="g1")
        assert 0.02 <= store.v4_alpha_state("A", ["g1"], 0.2)["g1"] <= 0.5
    assert store.v4_alpha_state("A", ["g1"], 0.2)["g1"] == pytest.approx(0.02)
    assert store.v4_bound_hits("A", ["g1"])["g1"] > 20
    assert store.v4_bound_hits("B", ["g1"])["g1"] == 0
    for i in range(30, 300):
        put_feedback(store, i, "A", "g1", 0.1, missed=False, level="g1")
    assert store.v4_alpha_state("A", ["g1"], 0.2)["g1"] == pytest.approx(0.5)


def test_scores_return_the_newest_in_order(store):
    for i in range(5):
        put_feedback(store, i, "A", "g1" if i % 2 else "g2", float(i))
    assert store.v4_scores("A", None, 3) == [2.0, 3.0, 4.0]
    assert store.v4_scores("A", "g1", 10) == [1.0, 3.0]


def test_a_duplicate_feedback_still_raises_and_adds_no_v4_row(store):
    put_feedback(store, 1, "A", "g1", 0.3)
    with pytest.raises(store_module.DuplicateOutcome):
        put_feedback(store, 1, "A", "g1", 0.3)
    assert rows(store, conformal_scores_v4) == 1 and state_row(store, aci_key("A", "g1"))[1] == 1


# ------------------------------------------------------------------------------------------------- pipeline: V4 range
def test_v4_prediction_uses_the_log_scale_margin_and_reports_the_path(v4, store):
    result = v4.predict(REQUEST, "req-v4-000001")
    stored = store.get_prediction("req-v4-000001")
    assert result["calibration_path"] == "pooled" and "calibration_path:pooled" in result["warnings"]
    expected = LogCQR(0.2, 300, 1.0).fit(*pd.read_csv(v4.model_dir / "calibration_set.csv")[["p10", "p90", "actual"]]
                                         .to_numpy().T)
    low, high = expected.interval(np.array([stored["p10_raw"]]), np.array([stored["p90_raw"]]))
    assert stored["p10"] == pytest.approx(low[0]) and stored["p90"] == pytest.approx(high[0])
    assert 0.0 <= stored["p10"] <= stored["p50"] <= stored["p90"] and stored["p10"] <= stored["estimate"] <= stored["p90"]


def test_a_group_with_enough_stored_scores_switches_to_the_group_path(v4, store):
    for i in range(100):
        put_feedback(store, i, VERSION, GROUP, 0.5 + 0.001 * i)
    again = v4.predict(REQUEST, "req-v4-000002")
    assert again["calibration_path"] == "group"
    other = v4.predict({**REQUEST, "department": "Paediatrics", "wing": "Annexe"}, "req-v4-000003")
    assert other["calibration_path"] == "pooled"                                   # a group with no scores of its own


# -------------------------------------------------------------------------------------------- feedback: atomic writes
def test_feedback_writes_the_v4_score_and_aci_state_with_the_outcome(v4, store):
    v4.predict(REQUEST, "req-v4-fb-0001")
    feedback_at(v4, "req-v4-fb-0001", 33.0)
    assert store.counts()["outcomes"] == 1 and len(store.recent_conformal_scores(10)) == 1
    stored = store.get_prediction("req-v4-fb-0001")
    expected = float(LogCQR().scores(stored["p10_raw"], stored["p90_raw"], 33.0))
    assert store.v4_scores(VERSION, GROUP, 10) == [pytest.approx(expected)]
    value, n = state_row(store, aci_key(VERSION, POOLED_GROUP))                      # a small group uses the pooled level
    assert n == 1 and value != 0.2
    assert state_row(store, "aci:alpha") is None                                    # the V3 key is never created in V4


def test_a_rolled_back_feedback_leaves_no_v4_state(v4, store, monkeypatch):
    from sqlalchemy.exc import OperationalError

    v4.predict(REQUEST, "req-v4-rb-0001")

    def failing(*args, **kwargs):
        raise OperationalError("update", {}, Exception("disk full"))

    monkeypatch.setattr(store_module, "bounded_aci_update", failing)         # the LAST write of the transaction fails
    with pytest.raises(FeedbackError) as failed:
        feedback_at(v4, "req-v4-rb-0001", 33.0)
    assert failed.value.code == 503
    monkeypatch.undo()
    assert store.counts()["outcomes"] == 0 and store.recent_conformal_scores(10) == []
    assert rows(store, conformal_scores_v4) == 0 and state_row(store, aci_key(VERSION, POOLED_GROUP)) is None
    assert store.bias_map() == {}
    v4.db_ok = True
    assert feedback_at(v4, "req-v4-rb-0001", 33.0)["recorded"] is True               # and a retry succeeds
    assert rows(store, conformal_scores_v4) == 1


def test_an_insert_failure_on_the_v4_table_rolls_everything_back(v4, store, monkeypatch):
    from sqlalchemy.exc import OperationalError

    v4.predict(REQUEST, "req-v4-rb-0002")
    original = store_module.insert

    def failing_insert(table, *args, **kwargs):
        if table is conformal_scores_v4:
            raise OperationalError("insert", {}, Exception("disk full"))
        return original(table, *args, **kwargs)

    monkeypatch.setattr(store_module, "insert", failing_insert)
    with pytest.raises(FeedbackError):
        feedback_at(v4, "req-v4-rb-0002", 33.0)
    monkeypatch.undo()
    assert store.counts()["outcomes"] == 0 and rows(store, conformal_scores) == 0 and store.bias_map() == {}


# --------------------------------------------------------------------------------------------------- model swap
def test_a_model_swap_starts_with_empty_scores_and_fresh_aci(store, deployed_model, tmp_path):
    first = pipeline_for(store, copy_model(deployed_model, tmp_path, "m1", version="v-one"))
    for i in range(3):
        first.predict(REQUEST, f"req-swap-{i:06d}")
        feedback_at(first, f"req-swap-{i:06d}", 40.0 + i)
    assert len(store.v4_scores("v-one", None, 10)) == 3
    assert state_row(store, aci_key("v-one", POOLED_GROUP))[1] == 3

    second = pipeline_for(store, copy_model(deployed_model, tmp_path, "m2", version="v-two"))   # the swap
    second.predict(REQUEST, "req-swap-000099")
    assert store.v4_scores("v-two", None, 10) == [] and store.v4_groups("v-two") == []
    assert store.v4_alpha_state("v-two", [POOLED_GROUP, GROUP], 0.2) == {POOLED_GROUP: 0.2, GROUP: 0.2}
    bias_map, calibrator, alpha_groups, alpha_pooled, available = second.online_state_v4_or_fallback(False)
    assert alpha_pooled == 0.2 and alpha_groups == {} and available
    assert calibrator.pooled.n == first._seeded_calibrator(False).pooled.n          # the seed only, none of v-one's scores
    assert len(store.v4_scores("v-one", None, 10)) == 3                              # the old version's rows are kept


# --------------------------------------------------------------------------------------------------- degraded mode
def glm_range(pipe, request_id):
    stored = pipe.store.get_prediction(request_id)
    return stored, (stored["p10_raw"], stored["p90_raw"])


def test_degraded_mode_without_a_fallback_calibration_never_uses_the_hybrids_margin(store, deployed_model, tmp_path):
    pipe = pipeline_for(store, copy_model(deployed_model, tmp_path, "broken", corrupt=True))
    assert pipe.status == "degraded" and pipe.loaded.manifest.fallback_calibration is None
    result = pipe.predict(REQUEST, "req-degraded-01")
    stored, (raw_low, raw_high) = glm_range(pipe, "req-degraded-01")
    assert result["model_kind"] == "glm_fallback" and result["calibration_path"] == "fallback_uncalibrated"
    assert "fallback_uncalibrated" in result["warnings"]
    assert stored["p10"] == pytest.approx(raw_low) and stored["p90"] == pytest.approx(raw_high)     # the GLM's own range
    hybrid_margin = pipe._seeded_calibrator(False).pooled.q_hat
    assert hybrid_margin > 0                                                       # so skipping it really is a difference
    feedback_at(pipe, "req-degraded-01", 30.0)
    assert rows(store, conformal_scores_v4) == 0                                    # nothing learned for an uncalibrated GLM


def test_the_hybrid_still_gets_its_margin_when_it_is_the_model_in_use(v4, store):
    v4.predict(REQUEST, "req-hybrid-0001")
    stored = store.get_prediction("req-hybrid-0001")
    assert stored["p90"] > stored["p90_raw"] or stored["p10"] < stored["p10_raw"]


def test_degraded_mode_uses_the_glms_own_calibration_when_the_manifest_has_one(store, deployed_model, tmp_path):
    held = pd.read_csv(deployed_model / "champion" / "calibration_set.csv")
    own = held.assign(p10=held["p10"] * 0.3, p90=held["p90"] * 0.8, department="General")       # an overconfident GLM
    broken = copy_model(deployed_model, tmp_path, "broken2", corrupt=True, fallback_calibration=own)
    pipe = pipeline_for(store, broken)
    result = pipe.predict(REQUEST, "req-degraded-02")
    stored, (raw_low, raw_high) = glm_range(pipe, "req-degraded-02")
    assert result["calibration_path"] == "fallback" and "fallback_uncalibrated" not in result["warnings"]
    expected = LogCQR(0.2, 300, 1.0).fit(own["p10"], own["p90"], own["actual"])
    low, high = expected.interval(np.array([raw_low]), np.array([raw_high]))
    assert stored["p10"] == pytest.approx(low[0]) and stored["p90"] == pytest.approx(high[0])
    hybrids = LogCQR(0.2, 300, 1.0).fit(held["p10"], held["p90"], held["actual"])
    h_low, h_high = hybrids.interval(np.array([raw_low]), np.array([raw_high]))
    assert stored["p90"] != pytest.approx(h_high[0])                               # not the hybrid's margin
    feedback_at(pipe, "req-degraded-02", 30.0)                                       # the GLM keeps its OWN state
    assert store.v4_scores(VERSION, None, 10) == [] and len(store.v4_scores(f"{VERSION}:fb", None, 10)) == 1


# ------------------------------------------------------------------------------------------------------- V3 as before
def test_v3_profile_is_unchanged(store, deployed_model):
    """V3: the range is the single additive margin, there is no V4 row or key, and the response has no new field."""
    pipe = pipeline_for(store, deployed_model / "champion", profile="v3")
    assert pipe.v4 is False
    result = pipe.predict(REQUEST, "req-v3-0000001")
    stored = store.get_prediction("req-v3-0000001")
    held = pd.read_csv(deployed_model / "champion" / "calibration_set.csv")
    cqr = ConformalCQR(pipe.serving["alpha"], pipe.serving["conformal_window"]).fit(held["p10"], held["p90"], held["actual"])
    low, mid, high, estimate = combine(stored["p10_raw"], stored["p50_raw"], stored["p90_raw"], bias=0.0,
                                       q_hat=cqr.q_hat, blend=pipe.serving["headline_blend"])
    assert (stored["p10"], stored["p50"], stored["p90"], stored["estimate"]) == (float(low), float(mid), float(high),
                                                                                  float(estimate))
    assert "calibration_path" not in result and not any(w.startswith("calibration_path") for w in result["warnings"])
    assert set(result) == {"request_id", "estimate", "range", "median", "baseline_minutes", "drivers", "model_version",
                           "model_kind", "status", "warnings"}
    created = parse_iso(stored["created_at"])
    pipe.clock = lambda: created + timedelta(minutes=40)
    pipe.feedback("req-v3-0000001", 35.0)
    assert rows(store, conformal_scores_v4) == 0
    with store.engine.connect() as conn:
        keys = sorted(r[0] for r in conn.execute(select(online_state.c.key)).all())
    assert keys == ["aci:alpha", "bias:New Wing"]                                    # exactly the V3 keys
    score = float(conformity_scores(stored["p10_raw"], stored["p90_raw"], 35.0))
    assert store.recent_conformal_scores(5) == [pytest.approx(score)]
