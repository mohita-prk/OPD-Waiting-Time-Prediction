"""V4 serving safeguard: the applied per-wing correction is shrunk by the outcomes seen (``WING_BIAS_SHRINK_N0``).

Found in the container tests: on an empty database ONE feedback of 0 minutes set the wing correction to the -60 cap and
the next estimate fell from 66.1 to 0.3 minutes. The safeguard is V4-profile only, is NOT pre-registered and is not part
of the final evaluation. The stored state, the V3 path and the S4 unit offsets are unchanged. Small synthetic models only.
"""

import json
from datetime import timedelta

import pytest

from opd.calibration.mondrian import POOLED_GROUP, clinic_group
from opd.calibration.online_bias import next_bias
from opd.calibration.shrinkage import clinic_unit, ewma_update, log_residual
from opd.config import load_config
from opd.serving.pipeline import WING_BIAS_SHRINK_N0, ServingPipeline, wing_bias_weight
from opd.serving.store import Store, parse_iso

REQUEST = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.0, "department": "General",
           "wing": "New Wing", "visit_date": None}
CAP = 60.0


@pytest.fixture()
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 'wing.db').as_posix()}")


def make(store, model_dir, profile, r=0.0):
    cfg = load_config(profile=profile)
    cfg["serving"]["cache_ttl_seconds"] = 0
    cfg["serving"].pop("shrinkage_r_file", None)
    pipe = ServingPipeline(cfg, store, model_dir)
    pipe.load()
    if r:
        pipe.shrinkage_r = r
    return pipe


@pytest.fixture()
def v4(store, deployed_model):
    return make(store, deployed_model / "champion", "v4")


def feedback_at(pipe, request_id, actual, minutes=40):
    pipe.clock = lambda: parse_iso(pipe.store.get_prediction(request_id)["created_at"]) + timedelta(minutes=minutes)
    return pipe.feedback(request_id, actual)


def logged_wing(store, request_id):
    return json.loads(store.get_prediction(request_id)["inputs"])["v4_output"]["wing_bias"]


# ------------------------------------------------------------------------------------------------ the weight
def test_the_weight_is_n_over_n_plus_n0_rises_with_n_and_approaches_one():
    assert WING_BIAS_SHRINK_N0 == 10
    assert wing_bias_weight(0) == 0.0
    assert wing_bias_weight(1) == pytest.approx(1 / 11)
    assert wing_bias_weight(10) == pytest.approx(0.5)
    assert wing_bias_weight(100) == pytest.approx(100 / 110)
    weights = [wing_bias_weight(n) for n in (0, 1, 2, 5, 10, 30, 100, 1000, 100000)]
    assert weights == sorted(weights) and len(set(weights)) == len(weights)
    assert all(0.0 <= w < 1.0 for w in weights) and weights[-1] > 0.9998


# ------------------------------------------------------------------------------------------------ the defect
def test_a_first_zero_minute_outcome_on_an_empty_store_moves_the_estimate_by_at_most_cap_over_11_and_never_collapses_it(store, v4):
    first = v4.predict(REQUEST, "req-wing-000001")
    assert first["estimate"] > 20.0                                  # the synthetic model gives a normal wait to start from
    feedback_at(v4, "req-wing-000001", 0.0)                          # one wrong / unusual outcome: the wait was 0 minutes
    stored = store.bias_state()["New Wing"]
    assert stored[1] == 1 and stored[0] == pytest.approx(-min(CAP, store.get_prediction("req-wing-000001")["p50_raw"]))
    second = v4.predict(REQUEST, "req-wing-000002")
    bound = CAP / (1 + WING_BIAS_SHRINK_N0)                          # 5.45 minutes
    applied = store.get_prediction("req-wing-000002")["bias_minutes"]
    assert applied == pytest.approx(stored[0] / 11) and abs(applied) <= bound + 1e-9
    assert abs(second["median"] - first["median"]) <= bound + 1e-6
    assert abs(second["estimate"] - first["estimate"]) <= bound + 0.5      # + the small move of the conformal margin / ACI
    assert second["estimate"] > 0.8 * first["estimate"]               # not collapsed (before the fix: 66.1 -> 0.3)
    wing = logged_wing(store, "req-wing-000002")
    assert wing["n"] == 1 and wing["weight"] == pytest.approx(1 / 11) and wing["n0"] == 10
    assert wing["stored_minutes"] == pytest.approx(stored[0], abs=1e-5)
    assert wing["applied_minutes"] == pytest.approx(applied, abs=1e-5)


def test_the_applied_correction_follows_a_persistent_shift_as_outcomes_accumulate(store, v4):
    base = v4.predict(REQUEST, "req-wing-100000")["median"]
    shifts, weights = [], []
    for i in range(30):
        shown = v4.predict(REQUEST, f"req-wing-{i + 1:06d}")
        feedback_at(v4, shown["request_id"], shown["estimate"] + 45.0, minutes=600)          # waits 45 minutes longer, every time
        after = v4.predict(REQUEST, f"req-wing-after{i:03d}")
        shifts.append(after["median"] - base)
        weights.append(logged_wing(store, f"req-wing-after{i:03d}")["weight"])
    assert weights == sorted(weights) and weights[0] < weights[-1] < 1.0
    assert weights[-1] == pytest.approx(30 / 40, abs=1e-5)
    assert shifts[-1] > shifts[0] + 15            # the correction grows with the evidence: the safeguard delays it, it does not block it


def test_the_stored_state_is_the_unshrunk_correction(store, v4):
    v4.predict(REQUEST, "req-wing-000010")
    result = feedback_at(v4, "req-wing-000010", 0.0)
    row = store.get_prediction("req-wing-000010")
    expected = next_bias(0.0, 0, 0.0 - row["p50_raw"], 0.1, 60.0)
    assert result["wing_correction_minutes"] == pytest.approx(expected, abs=0.01)
    assert store.bias_map()["New Wing"] == pytest.approx(expected)


# ------------------------------------------------------------------------------------------------ V3 unchanged
def test_the_v3_profile_applies_the_stored_correction_in_full(store, deployed_model):
    v3 = make(store, deployed_model / "champion", "v3")
    v3.predict(REQUEST, "req-wing-v3-0001")
    feedback_at(v3, "req-wing-v3-0001", 0.0)
    stored = store.bias_map()["New Wing"]
    v3.predict(REQUEST, "req-wing-v3-0002")
    row = store.get_prediction("req-wing-v3-0002")
    assert row["bias_minutes"] == pytest.approx(stored) and stored < -1.0           # weight 1 at n = 1, as before
    assert "v4_output" not in json.loads(row["inputs"])


# ------------------------------------------------------------------------------------------------ S4 offsets and ACI
def test_the_unit_offset_state_is_written_as_before_against_the_median_with_the_applied_correction(store, deployed_model):
    pipe = make(store, deployed_model / "champion", "v4", r=0.5)
    pipe.predict(REQUEST, "req-wing-000020")
    feedback_at(pipe, "req-wing-000020", 0.0)
    pipe.predict(REQUEST, "req-wing-000021")
    row = store.get_prediction("req-wing-000021")
    applied = row["bias_minutes"]
    assert applied != 0.0
    feedback_at(pipe, "req-wing-000021", 30.0)
    unit = clinic_unit(None, "New Wing", "General")
    ewma, n = store.v4_offset_state(pipe.loaded.manifest.version, [unit])[unit]
    first = ewma_update(0.0, 0, float(log_residual(0.0, store.get_prediction("req-wing-000020")["p50_raw"])), 0.1)
    expected = ewma_update(first, 1, float(log_residual(30.0, max(row["p50_raw"] + applied, 0.0))), 0.1)
    assert n == 2 and ewma == pytest.approx(expected)
    levels = store.v4_alpha_state(pipe.loaded.manifest.version, [POOLED_GROUP, clinic_group("General", "New Wing")], 0.2)
    assert any(v != 0.2 for v in levels.values())                                    # the bounded ACI still advances


def test_with_unit_offsets_enabled_the_wing_part_is_bounded_and_the_offset_part_is_logged_separately(store, deployed_model):
    """Honest note, not a safeguard: the S4 unit offset (k = n r / (n r + 1) is 0.25 at n = 1, r = 0.5; 0.40 at the frozen
    r = 0.65) is not touched here and moves the estimate by its own, larger amount after one 0-minute outcome. The wing
    correction contributes at most cap/11 of the change; the logged offset shows the rest."""
    pipe = make(store, deployed_model / "champion", "v4", r=0.5)
    first = pipe.predict(REQUEST, "req-wing-000030")
    feedback_at(pipe, "req-wing-000030", 0.0)
    second = pipe.predict(REQUEST, "req-wing-000031")
    row = store.get_prediction("req-wing-000031")
    assert abs(row["bias_minutes"]) <= CAP / 11 + 1e-9                               # the wing part
    logged = json.loads(row["inputs"])["v4_output"]["offset"]
    assert logged["n"] == 1 and logged["log_offset"] < 0.0                           # the S4 part, unchanged by this safeguard
    assert second["estimate"] < first["estimate"]
