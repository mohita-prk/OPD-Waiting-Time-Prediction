"""LabSession: an isolated second pipeline that never touches production state and uses the API's own predict path."""

import hashlib

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.main import app
from app.api.schemas import PredictionRequest
from opd.config import load_config
from opd.lab.generate import generate
from opd.lab.session import LabSession, SimClock
from opd.serving.pipeline import ServingPipeline
from opd.serving.store import Store, online_state, outcomes, prediction_log

PREDICTION_COLUMNS = ["p10", "p50", "p90", "estimate"]
API_KEY = "lab-test-key"
BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}


def production_counts(store: Store) -> dict[str, int]:
    with store.engine.connect() as conn:
        return {table.name: int(conn.execute(select(func.count()).select_from(table)).scalar())
                for table in (prediction_log, outcomes, online_state)}


@pytest.fixture()
def production(tmp_path, deployed_model):
    """A production-like pipeline on its own SQLite store, already holding one prediction and one outcome."""
    store = Store(f"sqlite:///{(tmp_path / 'production.db').as_posix()}")
    pipeline = ServingPipeline(load_config(), store, deployed_model / "champion")
    pipeline.load()
    shown = pipeline.predict({**BODY, "visit_date": None, "site": "default"}, "production-req-1")
    pipeline.feedback(shown["request_id"], 60.0)
    return pipeline


@pytest.fixture(scope="module")
def frame():
    return generate({"rows": 100, "seed": 3})[0]


def test_a_lab_run_leaves_the_production_store_untouched(production, frame):
    before = production_counts(production.store)
    assert before["prediction_log"] == 1 and before["outcomes"] == 1 and before["online_state"] > 0
    with LabSession(production) as session:
        session.score(frame.iloc[:30], rolling=False)
        session.score(frame.iloc[30:60], rolling=True)                       # rolling writes feedback, but to the lab store
        assert session.store.url != production.store.url
        assert production_counts(session.store)["prediction_log"] == 60 and production_counts(session.store)["outcomes"] == 30
    assert production_counts(production.store) == before


def test_the_lab_never_reuses_the_production_store_object_or_file(production):
    with LabSession(production) as session:
        assert session.store is not production.store and session.pipeline is not production
        assert session.db_path.name == "lab.db" and "opd-lab-" in str(session.db_path)
        assert session.pipeline.outbox is None and session.pipeline.shadow is None and session.pipeline.challenger is None


def test_temp_database_is_removed_on_close(production, frame):
    session = LabSession(production)
    session.score(frame.iloc[:3])
    path, folder = session.db_path, session.dir
    assert path.is_file()
    session.close()
    assert not path.exists() and not folder.exists()
    session.close()                                                          # a second close is harmless
    with pytest.raises(RuntimeError, match="closed"):
        session.score(frame.iloc[:1])


def test_temp_database_is_removed_when_the_with_block_fails(production):
    with pytest.raises(KeyError), LabSession(production) as session:
        path = session.db_path
        raise KeyError("boom")
    assert not path.exists()


def test_request_has_exactly_the_api_fields(production, frame):
    with LabSession(production) as session:
        request = session.request_of(frame.iloc[0])
    assert set(request) == set(PredictionRequest.model_fields)
    assert PredictionRequest(**request).model_dump() == request              # the API's own validation accepts it unchanged
    assert request["visit_date"].isoformat() == frame.iloc[0]["date"]


def test_a_row_with_a_missing_input_is_refused(production, frame):
    row = frame.iloc[0].copy()
    row["avg_consult_min"] = float("nan")
    with LabSession(production) as session, pytest.raises(ValueError, match="avg_consult_min"):
        session.request_of(row)


def test_lab_prediction_equals_the_api_predict_for_the_same_row(deployed_model, tmp_path, monkeypatch, frame):
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")        # a FRESH production store
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(API_KEY.encode()).hexdigest())
    with TestClient(app, headers={"X-API-Key": API_KEY}) as client, LabSession(app.state.pipeline) as session:
        scored = session.score(frame.iloc[:5])
        for position in range(5):
            request = session.request_of(frame.iloc[position])
            body = {**request, "visit_date": request["visit_date"].isoformat()}
            api = client.post("/predict", json=body).json()
            row = scored.iloc[position]
            assert (row["p10"], row["p50"], row["p90"], row["estimate"]) == (
                api["range"]["low"], api["median"], api["range"]["high"], api["estimate"])


def test_scoring_only_the_first_rows_gives_the_same_predictions_as_scoring_all(production, frame):
    """Leak check: with rolling=False a row's prediction cannot depend on the rows after it (or before it)."""
    with LabSession(production) as one:
        first = one.score(frame.iloc[:50])
    with LabSession(production) as two:
        everything = two.score(frame)
    pd.testing.assert_frame_equal(first[PREDICTION_COLUMNS].reset_index(drop=True),
                                  everything[PREDICTION_COLUMNS].iloc[:50].reset_index(drop=True))
    assert len(everything) == 100 and set(PREDICTION_COLUMNS + ["request_id"]) <= set(everything.columns)
    assert (everything["p10"] <= everything["estimate"]).all() and (everything["estimate"] <= everything["p90"]).all()


def test_rolling_feeds_the_actuals_back_and_can_change_later_rows(production, frame):
    with LabSession(production) as plain:
        base = plain.score(frame.iloc[:60])
    with LabSession(production) as rolling:
        learned = rolling.score(frame.iloc[:60], rolling=True)
        assert rolling.feedback_rejected == 0
        assert production_counts(rolling.store)["outcomes"] == 60
    assert learned.loc[0, PREDICTION_COLUMNS].tolist() == base.loc[0, PREDICTION_COLUMNS].tolist()   # row 1 saw no feedback
    assert not learned[PREDICTION_COLUMNS].equals(base[PREDICTION_COLUMNS])                         # later rows did


def test_a_rolling_run_needs_the_actual_wait(production, frame):
    with LabSession(production) as session, pytest.raises(ValueError, match="actual wait"):
        session.score(frame.iloc[:2].drop(columns=["wait_min"]), rolling=True)


def test_latency_summary(production, frame):
    with LabSession(production) as session:
        assert session.latency() == {"p50_ms": None, "p95_ms": None, "rows_per_s": None, "n": 0}
        session.score(frame.iloc[:20])
        latency = session.latency()
    assert latency["n"] == 20 and 0 < latency["p50_ms"] <= latency["p95_ms"] and latency["rows_per_s"] > 0


def test_sim_clock_is_settable():
    clock = SimClock()
    stamp = clock()
    assert clock() == stamp                                                  # frozen until set
    later = stamp.replace(year=2030)
    clock.now = later
    assert clock() == later
