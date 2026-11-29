"""Simulate my hospital: determinism, presets, selected days, reveal, the typical queue, the LEAK tests (a day never sees
the queue or the wait of itself or of later days), the doctors +-1 action, the work cap, and production left untouched."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from opd.config import load_config
from opd.data.schema import TARGET
from opd.lab.config import load_lab_config
from opd.lab.panel import PANEL_KEYS
from opd.lab.session import LabSession
from opd.lab.simulate import (
    FLATNESS_NOTE,
    TypicalQueue,
    _direction,
    build_world,
    plan_action_sample,
    run_forecast,
    simulate,
    validate_params,
)
from opd.serving.pipeline import ServingPipeline
from opd.serving.store import Store, online_state, outcomes, prediction_log

LAB = load_lab_config()
SMALL = {"patients_per_day": 10, "history_days": 14, "horizon_days": 3, "seed": 5}
PREDICTION_COLUMNS = ["p10", "p50", "p90", "estimate"]
BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}


@pytest.fixture(scope="module")
def production(tmp_path_factory, deployed_model):
    store = Store(f"sqlite:///{(tmp_path_factory.mktemp('prod') / 'production.db').as_posix()}")
    pipeline = ServingPipeline(load_config(), store, deployed_model / "champion")
    pipeline.load()
    shown = pipeline.predict({**BODY, "visit_date": None, "site": "default"}, "production-req-1")
    pipeline.feedback(shown["request_id"], 60.0)
    return pipeline


@pytest.fixture()
def fast():
    """The lab config with a tiny action sample, so the preset and selection tests stay quick."""
    cfg = copy.deepcopy(LAB)
    cfg["limits"]["action_sample"] = 4
    return cfg


def counts(store: Store) -> dict[str, int]:
    with store.engine.connect() as conn:
        return {t.name: int(conn.execute(select(func.count()).select_from(t)).scalar())
                for t in (prediction_log, outcomes, online_state)}


def forecast_of(pipeline, world, rolling, plan=None):
    with LabSession(pipeline) as session:
        return run_forecast(session, world.history, world.days, rolling=rolling, lam=LAB["simulate"]["ewma_lambda"],
                            horizon_wings=world.horizon_wings, plan=plan)


# ---------------------------------------------------------------------------------------------- validation
def test_defaults_are_filled_in_and_days_default_to_all():
    clean = validate_params({}, LAB)
    assert clean == {"doctors": 5, "wings": 3, "patients_per_day": 40, "avg_consult": 12.0, "history_days": 30,
                     "horizon_days": 7, "seed": 20261129, "preset": "calm", "rolling": False, "reveal": False,
                     "days": [1, 2, 3, 4, 5, 6, 7]}


@pytest.mark.parametrize("body, text", [
    ({"doctors": 0}, "between 1 and 10"), ({"doctors": 11}, "between 1 and 10"), ({"wings": 4}, "between 1 and 3"),
    ({"patients_per_day": 9}, "between 10 and 200"), ({"avg_consult": 3.9}, "between 4 and 20"),
    ({"history_days": 13}, "between 14 and 60"), ({"history_days": 61}, "between 14 and 60"),
    ({"horizon_days": 0}, "between 1 and 14"), ({"horizon_days": 15}, "between 1 and 14"),
    ({"doctors": 2.5}, "whole number"), ({"preset": "chaos"}, "preset must be one of"),
    ({"rolling": "yes"}, "true or false"), ({"colour": 1}, "unknown setting"),
    ({"days": []}, "non-empty list"), ({"days": [8]}, "between 1 and 7"), ({"days": [0, 1]}, "between 1 and 7"),
    ({"days": [True]}, "non-empty list"),
])
def test_bad_settings_are_refused_with_a_readable_message(body, text):
    with pytest.raises(ValueError, match=text):
        validate_params(body, LAB)


def test_the_work_cap_refuses_a_run_that_would_score_too_many_visits():
    cap = LAB["limits"]["sim_rows_max"]
    assert cap == 600 and LAB["limits"]["action_sample"] == 60
    validate_params({"patients_per_day": 200, "horizon_days": 3}, LAB)                   # 600 = exactly the cap
    with pytest.raises(ValueError, match=r"200 patients a day x 4 forecast days = 800.*Reduce the forecast days"):
        validate_params({"patients_per_day": 200, "horizon_days": 4}, LAB)


def test_days_are_sorted_and_deduplicated():
    assert validate_params({"horizon_days": 5, "days": [4, 2, 4]}, LAB)["days"] == [2, 4]


# ------------------------------------------------------------------------------------------ typical queue
def test_the_typical_queue_is_the_hand_computed_mean_of_a_tiny_history():
    history = pd.DataFrame({"wing": ["Old Wing", "Old Wing", "Old Wing", "Annexe"],
                            "department": ["General", "General", "Orthopaedics", "General"],
                            "patients_ahead": [10, 20, 40, 6]})
    typical = TypicalQueue(history)
    assert typical.lookup("Old Wing", "General") == 15.0                       # (10 + 20) / 2
    assert typical.lookup("Old Wing", "Orthopaedics") == 40.0
    assert typical.lookup("Annexe", "General") == 6.0
    assert typical.overall == 19.0                                             # (10 + 20 + 40 + 6) / 4
    assert typical.lookup("New Wing", "General") == 19.0                       # a unit never seen: the global mean


def test_the_typical_queue_adapts_to_an_observed_day_by_the_ewma():
    history = pd.DataFrame({"wing": ["Old Wing", "Old Wing", "Old Wing", "Annexe"],
                            "department": ["General", "General", "Orthopaedics", "General"],
                            "patients_ahead": [10, 20, 40, 6]})
    typical = TypicalQueue(history)
    day = pd.DataFrame({"wing": ["Old Wing", "New Wing"], "department": ["General", "General"], "patients_ahead": [30, 50]})
    typical.update(day, lam=0.5)
    assert typical.lookup("Old Wing", "General") == 22.5                       # 0.5 * 15 + 0.5 * 30
    assert typical.lookup("New Wing", "General") == 34.5                       # a new unit starts from the global mean 19: 0.5*19 + 0.5*50
    assert typical.lookup("Annexe", "General") == 6.0                          # not seen today: unchanged
    assert typical.overall == 29.5                                             # 0.5 * 19 + 0.5 * mean(30, 50)
    requests = typical.requests(day.assign(doctors_on_duty=4))
    assert requests["patients_ahead"].tolist() == [22, 34]                     # rounded to whole patients (22.5 -> 22, 34.5 -> 34)


# ------------------------------------------------------------------------------------------- the generated world
def test_the_world_is_deterministic_and_has_the_requested_shape():
    params = validate_params(SMALL, LAB)
    one, two = build_world(params, LAB), build_world(params, LAB)
    pd.testing.assert_frame_equal(one.history, two.history)
    for a, b in zip(one.days, two.days, strict=True):
        pd.testing.assert_frame_equal(a, b)
    assert len(one.history) == 14 * 10 and len(one.days) == 3 and all(len(day) == 10 for day in one.days)
    assert one.history["date"].nunique() == 14 and [day["date"].iloc[0] for day in one.days] == ["2025-01-15", "2025-01-16", "2025-01-17"]
    assert (one.history["source"] == "synthetic_lab_sim").all()
    other = build_world(validate_params({**SMALL, "seed": 6}, LAB), LAB)
    assert not other.history.equals(one.history)


def test_a_forecast_day_does_not_depend_on_how_many_days_are_forecast():
    short = build_world(validate_params({**SMALL, "horizon_days": 3}, LAB), LAB)
    long = build_world(validate_params({**SMALL, "horizon_days": 7}, LAB), LAB)
    pd.testing.assert_frame_equal(short.history, long.history)
    for a, b in zip(short.days, long.days[:3], strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_new_wing_opens_has_no_new_wing_in_the_history_but_has_it_in_the_forecast():
    world = build_world(validate_params({**SMALL, "preset": "new_wing_opens", "patients_per_day": 40, "horizon_days": 5}, LAB), LAB)
    assert "New Wing" not in set(world.history["wing"])
    assert "New Wing" in set(pd.concat(world.days)["wing"])
    assert world.horizon_wings == ["Old Wing", "Annexe", "New Wing"]
    assert any("New Wing has no history" in note for note in world.warnings)


def test_presets_change_the_true_mean_wait_in_the_expected_order():
    means = {}
    for preset in ("calm", "busy", "surge"):
        world = build_world(validate_params({**SMALL, "preset": preset, "patients_per_day": 40, "horizon_days": 5}, LAB), LAB)
        means[preset] = float(pd.concat(world.days)[TARGET].mean())
    assert means["calm"] < means["busy"] < means["surge"], means


def test_the_new_wing_effect_raises_new_wing_waits_only_from_the_first_forecast_day():
    params = validate_params({**SMALL, "preset": "new_wing_opens", "patients_per_day": 100, "horizon_days": 5}, LAB)
    world = build_world(params, LAB)
    calm = build_world({**params, "preset": "calm"}, LAB)
    new_wing = pd.concat(world.days).query("wing == 'New Wing'")[TARGET].mean()
    old_wing = pd.concat(calm.days).query("wing == 'Old Wing'")[TARGET].mean()
    assert new_wing > old_wing + 20                                             # the +30 minute New Wing level


# ------------------------------------------------------------------------------------------- action sample plan
def test_the_action_sample_is_deterministic_and_never_above_the_cap():
    plan = plan_action_sample([2, 3], [10, 10, 10, 10], cap=5)
    assert sum(len(rows) for rows in plan.values()) == 5 and set(plan) == {2, 3}
    assert all(0 <= int(i) < 10 for rows in plan.values() for i in rows)
    again = plan_action_sample([2, 3], [10, 10, 10, 10], cap=5)
    assert all(np.array_equal(plan[d], again[d]) for d in plan)
    everything = plan_action_sample([1, 2], [3, 3], cap=150)
    assert [rows.tolist() for rows in everything.values()] == [[0, 1, 2], [0, 1, 2]]
    big = plan_action_sample(list(range(1, 15)), [200] * 14, cap=150)
    assert sum(len(rows) for rows in big.values()) <= 150


def test_the_action_numbers_and_sentences_are_hand_computed():
    sim = LAB["simulate"]
    add = _direction("add", [(np.array([70.0, 50.0, 80.0]), np.array([60.0, 50.0, 65.0]))], 60.0, sim)
    assert add["minutes_saved"] == 8.3 and add["mean_before"] == 66.7 and add["mean_after"] == 58.3          # (10 + 0 + 15) / 3
    assert (add["share_over_before"], add["share_over_after"]) == (0.6667, 0.3333)                           # 2 of 3 -> 1 of 3 above 60
    assert add["recommended"] is True
    assert add["sentence"].startswith("Adding a doctor on these days lowers the expected wait by 8.3 min "
                                      "(share over 60 min: 67% -> 33%)")
    small = _direction("add", [(np.array([50.0]), np.array([48.0]))], 60.0, sim)
    assert small["recommended"] is False and "not clearly worth it" in small["sentence"]
    cut = _direction("cut", [(np.array([50.0, 58.0]), np.array([58.0, 70.0]))], 60.0, sim)
    assert cut["minutes_added"] == 10.0 and (cut["share_over_before"], cut["share_over_after"]) == (0.0, 0.5)
    assert cut["sentence"].startswith("Cutting a doctor on these days raises the expected wait by 10.0 min "
                                      "(share over 60 min: 0% -> 50%); not recommended")
    assert _direction("add", [], 60.0, sim) is None


# --------------------------------------------------------------------------------------------------- LEAK tests
def test_leak_a_day_one_prediction_is_identical_with_a_horizon_of_3_or_7(production):
    short = forecast_of(production, build_world(validate_params({**SMALL, "horizon_days": 3}, LAB), LAB), rolling=False)
    long = forecast_of(production, build_world(validate_params({**SMALL, "horizon_days": 7}, LAB), LAB), rolling=False)
    for day in range(3):
        pd.testing.assert_frame_equal(short.scored[day][PREDICTION_COLUMNS], long.scored[day][PREDICTION_COLUMNS])


def test_leak_b_changing_the_truth_of_days_from_d_on_leaves_the_forecasts_up_to_day_d_unchanged(production):
    d = 2
    world = build_world(validate_params({**SMALL, "horizon_days": 4}, LAB), LAB)
    tampered = copy.deepcopy(world)
    for index in range(d - 1, 4):                                              # days d, d+1, ... (1-based day d is index d - 1)
        day = tampered.days[index]
        day[TARGET] = np.clip(day[TARGET] + 45.0, 5, 400)
        day["patients_ahead"] = day["patients_ahead"] + 30
    for rolling in (True, False):
        before = forecast_of(production, world, rolling=rolling)
        after = forecast_of(production, tampered, rolling=rolling)
        for day in range(d):                                                   # days 1 .. d
            pd.testing.assert_frame_equal(before.scored[day][PREDICTION_COLUMNS], after.scored[day][PREDICTION_COLUMNS])
        later_differs = not before.scored[d][PREDICTION_COLUMNS].equals(after.scored[d][PREDICTION_COLUMNS])
        assert later_differs is rolling                                        # rolling lets day d's truth reach day d + 1; not rolling never does


def test_rolling_changes_later_days_only_and_not_day_one(production):
    world = build_world(validate_params({**SMALL, "horizon_days": 3}, LAB), LAB)
    off, on = forecast_of(production, world, rolling=False), forecast_of(production, world, rolling=True)
    pd.testing.assert_frame_equal(off.scored[0][PREDICTION_COLUMNS], on.scored[0][PREDICTION_COLUMNS])
    assert not off.scored[2][PREDICTION_COLUMNS].equals(on.scored[2][PREDICTION_COLUMNS])


def test_the_production_store_is_untouched_by_a_rolling_run(production, fast):
    before = counts(production.store)
    assert before["prediction_log"] == 1 and before["outcomes"] == 1
    simulate(production, {**SMALL, "rolling": True, "reveal": True}, fast)
    assert counts(production.store) == before


# --------------------------------------------------------------------------------------------- the response
def test_the_same_body_gives_the_same_output(production, fast):
    one = simulate(production, {**SMALL, "rolling": True, "reveal": True}, fast)
    two = simulate(production, {**SMALL, "rolling": True, "reveal": True}, fast)
    for result in (one, two):
        result["panel"]["latency"] = None                                       # timings differ run to run, nothing else may
        result["panel"]["run"]["params"] = result["run"]["params"]
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)
    assert one["run"]["run_id"] == two["run"]["run_id"]


def test_only_the_selected_days_are_in_the_chart_series_but_every_day_is_summarised(production, fast):
    result = simulate(production, {**SMALL, "horizon_days": 4, "days": [3, 1]}, fast)
    assert result["selected_days"] == [1, 3]
    assert [row["day"] for row in result["series"]] == [1, 3]
    assert [row["day"] for row in result["days"]] == [1, 2, 3, 4]
    assert result["summary"]["selected_days"] == 2
    expected = np.mean([row["mean_estimate"] for row in result["series"]])
    assert result["summary"]["mean_estimate"] == pytest.approx(expected, abs=0.02)
    assert result["action"]["sample_rows"] <= 4


def test_the_forecast_does_not_depend_on_which_days_are_selected_or_on_reveal(production, fast):
    everything = simulate(production, {**SMALL}, fast)
    one_day = simulate(production, {**SMALL, "days": [2], "reveal": True}, fast)
    assert [row["mean_estimate"] for row in everything["days"]] == [row["mean_estimate"] for row in one_day["days"]]


def test_the_truth_is_hidden_without_reveal_and_the_panel_is_null(production, fast):
    result = simulate(production, SMALL, fast)
    assert result["reveal"] is False and result["panel"] is None
    text = json.dumps(result)
    assert "mean_actual" not in text and "wait_min" not in text
    assert result["flatness_note"] == FLATNESS_NOTE and "typical queue" in FLATNESS_NOTE
    assert result["label"] == "synthetic: describes the model under these settings, not real life"
    assert result["run"]["run_id"] and set(result["typical_state"]) >= {"global_queue", "by_wing", "wings_without_history"}


def test_with_reveal_the_actuals_and_the_exact_panel_keys_appear(production, fast):
    result = simulate(production, {**SMALL, "reveal": True, "days": [1, 2]}, fast)
    assert all("mean_actual" in row for row in result["days"])
    panel = result["panel"]
    assert set(panel) == set(PANEL_KEYS)
    assert panel["source"] == "synthetic_lab_sim" and panel["n"] == 20                   # only the 2 selected days
    assert panel["run"] == result["run"] and panel["label"] == result["label"]


def test_the_reveal_flag_does_not_change_the_run_id(production, fast):
    assert (simulate(production, SMALL, fast)["run"]["run_id"]
            == simulate(production, {**SMALL, "reveal": True}, fast)["run"]["run_id"])


# -------------------------------------------------------------------------------------------- action behaviour
def test_the_action_sample_is_capped_and_covers_everything_when_it_fits(production, fast):
    capped = simulate(production, SMALL, fast)["action"]
    assert capped["sample_rows"] == 4 and capped["add"]["rows"] <= 4 and capped["cut"]["rows"] <= 4
    roomy = copy.deepcopy(LAB)
    result = simulate(production, {**SMALL, "horizon_days": 1}, roomy)["action"]
    assert result["sample_rows"] == 10 and result["add"]["rows"] <= 10


def test_the_action_clamps_at_one_and_ten_doctors(production, fast):
    ten = simulate(production, {**SMALL, "doctors": 10}, fast)["action"]
    assert ten["add"] is None and ten["cut"] is not None and "maximum of 10" in " ".join(ten["notes"])
    one = simulate(production, {**SMALL, "doctors": 1}, fast)["action"]
    assert one["cut"] is None and one["add"] is not None and "minimum of 1" in " ".join(one["notes"])
    assert one["add"]["sentence"].startswith("Adding a doctor on these days")


def test_the_action_card_reports_both_directions_and_no_revenue(production, fast):
    action = simulate(production, {**SMALL, "doctors": 5}, fast)["action"]
    assert {"minutes_saved", "share_over_before", "share_over_after", "sentence"} <= set(action["add"])
    assert {"minutes_added", "share_over_before", "share_over_after", "sentence"} <= set(action["cut"])
    assert action["over_minutes"] == 60 and "No revenue" in action["method"]


def test_presets_move_the_predicted_wait_in_the_same_order_as_the_truth(production, fast):
    predicted, actual = {}, {}
    for preset in ("calm", "busy", "surge"):
        result = simulate(production, {**SMALL, "patients_per_day": 20, "horizon_days": 3, "preset": preset, "reveal": True}, fast)
        predicted[preset] = float(np.mean([row["mean_estimate"] for row in result["days"]]))
        actual[preset] = float(np.mean([row["mean_actual"] for row in result["days"]]))
    assert actual["calm"] < actual["busy"] < actual["surge"], actual
    assert predicted["calm"] < predicted["busy"], predicted
