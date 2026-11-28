"""Database store, serving pipeline, live monitor and shadow report (Rohan)."""

import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from opd.config import load_config
from opd.serving.live_monitor import live_metrics
from opd.serving.pipeline import FeedbackError, ServingPipeline
from opd.serving.shadow_report import shadow_report
from opd.serving.store import Store

REQUEST = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.0, "department": "General",
           "wing": "New Wing", "visit_date": None}


@pytest.fixture()
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")


@pytest.fixture()
def pipeline(store, deployed_model):
    pipe = ServingPipeline(load_config(), store, deployed_model / "champion", deployed_model / "challenger")
    pipe.load()
    return pipe


def test_store_logs_predictions_outcomes_and_joins_them(store):
    record = {"request_id": "r" * 12, "created_at": "2026-11-26T00:00:00Z", "inputs": {"a": 1},
              "wing": "Old Wing", "p10": 40.0, "p50": 60.0, "p90": 80.0, "estimate": 65.0,
              "p10_raw": 41.0, "p50_raw": 61.0, "p90_raw": 79.0, "bias_minutes": 0.0,
              "model_version": "t", "model_kind": "hybrid"}
    store.log_prediction(record)
    assert store.get_prediction("r" * 12)["estimate"] == 65.0
    assert store.get_prediction("missing") is None
    assert not store.has_outcome("r" * 12)
    store.record_outcome("r" * 12, 70.0)
    assert store.has_outcome("r" * 12)
    joined = store.joined_outcomes()
    assert joined.loc[0, "actual_wait_min"] == 70.0
    assert store.counts() == {"predictions": 1, "outcomes": 1}
    assert store.logged_inputs().loc[0, "a"] == 1


def test_bias_updates_from_many_threads_lose_nothing(store):
    """Replicas update the same row at the same time; the row lock keeps every update."""
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: store.update_bias("New Wing", 10.0, 0.1, 60.0), range(40)))
    assert store.bias_map()["New Wing"] == pytest.approx(10.0)
    with store.engine.connect() as conn:
        from sqlalchemy import select

        from opd.serving.store import online_state
        row_count = conn.execute(select(online_state.c.n)
                                 .where(online_state.c.key == "bias:New Wing")).scalar()
    assert row_count == 40


def test_conformal_scores_come_back_oldest_first_and_limited(store):
    for i in range(10):
        store.add_conformal_score(f"id{i:08d}", float(i))
    assert store.recent_conformal_scores(4) == [6.0, 7.0, 8.0, 9.0]


def test_prediction_has_everything_the_ui_needs(pipeline):
    result = pipeline.predict(REQUEST, "req-0000001")
    assert result["range"]["low"] <= result["median"] <= result["estimate"] <= result["range"]["high"]
    assert result["model_kind"] == "hybrid" and result["status"] == "ready"
    assert result["baseline_minutes"] > 0 and len(result["drivers"]) >= 6


def test_drivers_add_up_to_the_estimate(pipeline):
    for patients in (5, 40, 75):
        result = pipeline.predict({**REQUEST, "patients_ahead": patients}, f"req-sum-{patients:04d}")
        total = result["baseline_minutes"] + sum(d["minutes"] for d in result["drivers"])
        assert total == pytest.approx(result["estimate"], abs=0.35)       # rounding to 0.1 and 0.01


def test_more_patients_means_a_longer_estimate_even_far_outside_the_training_range(pipeline):
    estimates = [pipeline.predict({**REQUEST, "patients_ahead": n}, f"req-mono-{n:04d}")["estimate"]
                 for n in (20, 80, 150, 250)]
    assert estimates == sorted(estimates) and estimates[-1] > estimates[1] + 50


def test_out_of_range_inputs_produce_a_warning(pipeline):
    inside = pipeline.predict(REQUEST, "req-inside-01")
    outside = pipeline.predict({**REQUEST, "patients_ahead": 150}, "req-outside-1")
    assert inside["warnings"] == []
    assert any("patients_ahead" in w for w in outside["warnings"])


def test_unit_mistakes_and_missing_values_are_cleaned_before_the_model(pipeline):
    metres = pipeline.predict({**REQUEST, "distance_km": 12.0}, "req-units-001")
    assert metres["estimate"] > 0
    sentinel = pipeline.predict({**REQUEST, "avg_consult_min": -999}, "req-sentinel-1")
    assert sentinel["estimate"] > 0                 # -999 became "missing" and was handled


def test_feedback_updates_the_wing_correction_and_shifts_the_next_prediction(pipeline):
    first = pipeline.predict(REQUEST, "req-shift-0000")
    for i in range(12):
        shown = pipeline.predict(REQUEST, f"req-shift-{i + 1:04d}")
        pipeline.feedback(shown["request_id"], first["estimate"] + 45)      # waits 45 min longer
    later = pipeline.predict(REQUEST, "req-shift-after")
    assert later["median"] > first["median"] + 20
    assert any(d["key"] == "recent_correction" for d in later["drivers"])
    other_wing = pipeline.predict({**REQUEST, "wing": "Old Wing"}, "req-oldwing-01")
    assert not any(d["key"] == "recent_correction" for d in other_wing["drivers"])


def test_feedback_for_unknown_or_repeated_requests_is_refused(pipeline):
    with pytest.raises(FeedbackError) as unknown:
        pipeline.feedback("no-such-request", 50.0)
    assert unknown.value.code == 404
    shown = pipeline.predict(REQUEST, "req-twice-0001")
    pipeline.feedback(shown["request_id"], 55.0)
    with pytest.raises(FeedbackError) as twice:
        pipeline.feedback(shown["request_id"], 56.0)
    assert twice.value.code == 409


def test_live_metrics_report_coverage_and_error_from_feedback(pipeline, store):
    cfg = load_config()
    assert live_metrics(store, cfg)["status"] == "no_feedback"
    for i in range(25):
        shown = pipeline.predict(REQUEST, f"req-live-{i:05d}")
        pipeline.feedback(shown["request_id"], shown["median"] + (i % 5))
    metrics = live_metrics(store, cfg)
    assert metrics["n_feedback"] == 25 and metrics["status"] in ("ok", "coverage_alert")
    assert metrics["coverage"] > 0.5 and metrics["mae"] > 0
    assert "New Wing" in metrics["wing_mae"]


def test_shadow_model_predicts_silently_and_the_report_compares_it(pipeline, store):
    assert shadow_report(store)["status"] == "no_shadow_data"
    for i in range(6):
        shown = pipeline.predict(REQUEST, f"req-shadow-{i:04d}")
        assert shown["model_kind"] == "hybrid"                  # the patient only sees the champion
    assert shadow_report(store)["status"] == "waiting_for_outcomes"
    for i in range(6):
        pipeline.feedback(f"req-shadow-{i:04d}", 70.0)
    report = shadow_report(store)
    assert report["n_with_outcome"] == 6
    assert report["status"] in ("champion_holds", "shadow_better")
    assert report["champion_mae"] >= 0 and report["shadow_mae"] >= 0


def test_corrupted_main_model_falls_back_to_the_glm_and_still_answers(store, deployed_model, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(deployed_model / "champion", broken)
    with (broken / "model.joblib").open("ab") as handle:
        handle.write(b"corruption")
    pipe = ServingPipeline(load_config(), store, broken)
    pipe.load()
    assert pipe.ready and pipe.status == "degraded"
    result = pipe.predict(REQUEST, "req-degraded-1")
    assert result["model_kind"] == "glm_fallback" and result["drivers"] == []
    assert result["range"]["low"] < result["estimate"] < result["range"]["high"] + 1


def test_no_model_at_all_means_not_ready(store, tmp_path):
    pipe = ServingPipeline(load_config(), store, tmp_path / "nothing")
    pipe.load()
    assert not pipe.ready and pipe.status == "unavailable"


def test_a_broken_shadow_model_never_stops_the_api(store, deployed_model, tmp_path):
    shadow = tmp_path / "shadow"
    shutil.copytree(deployed_model / "challenger", shadow)
    (shadow / "model.joblib").write_bytes(b"not a model")
    pipe = ServingPipeline(load_config(), store, deployed_model / "champion", shadow)
    pipe.load()
    assert pipe.shadow is None
    assert pipe.predict(REQUEST, "req-noshadow-1")["estimate"] > 0


# ---------------------------------------------------------------------------------- atomic feedback (v3)
def test_concurrent_duplicate_feedback(pipeline, store):
    """Two requests answer the same prediction at the same moment: exactly one succeeds, the other gets 409,
    and the outcome, the wing correction and the conformal score are each recorded once."""
    import threading

    from sqlalchemy import select

    from opd.serving.pipeline import FeedbackError
    from opd.serving.store import online_state

    shown = pipeline.predict(REQUEST, "duplicate-test-0001")
    barrier = threading.Barrier(2)
    results: list = []

    def answer(actual):
        barrier.wait()
        try:
            results.append(("ok", pipeline.feedback(shown["request_id"], actual)))
        except FeedbackError as error:
            results.append(("error", error.code))

    threads = [threading.Thread(target=answer, args=(90.0 + i,)) for i in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(kind for kind, _ in results) == ["error", "ok"]
    assert [value for kind, value in results if kind == "error"] == [409]
    assert store.counts()["outcomes"] == 1
    assert len(store.recent_conformal_scores(10)) == 1
    with store.engine.connect() as conn:
        rows = conn.execute(select(online_state.c.n).where(online_state.c.key == f"bias:{REQUEST["wing"]}")).all()
    assert [r[0] for r in rows] == [1]


def test_a_failure_in_the_middle_of_feedback_leaves_nothing_half_done(pipeline, store, monkeypatch):
    """Outcome, correction and score are one transaction: if the last insert fails, the first two roll back."""
    from sqlalchemy.exc import OperationalError

    from opd.serving import store as store_module
    from opd.serving.pipeline import FeedbackError

    shown = pipeline.predict(REQUEST, "atomic-test-00001")
    original = store_module.insert

    def failing_insert(table, *args, **kwargs):
        if table is store_module.conformal_scores:
            raise OperationalError("insert", {}, Exception("disk full"))
        return original(table, *args, **kwargs)

    monkeypatch.setattr(store_module, "insert", failing_insert)
    with pytest.raises(FeedbackError) as failed:
        pipeline.feedback(shown["request_id"], 99.0)
    assert failed.value.code == 503
    monkeypatch.setattr(store_module, "insert", original)
    assert store.counts()["outcomes"] == 0 and store.recent_conformal_scores(10) == []
    assert store.bias_map() == {}                                      # the correction was rolled back too
    pipeline.db_ok = True
    assert pipeline.feedback(shown["request_id"], 99.0)["recorded"] is True      # and a retry succeeds
