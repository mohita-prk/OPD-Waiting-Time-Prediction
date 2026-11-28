"""Store behaviour on a real Postgres (Harsh / Rohan).

The unit tests run on SQLite, which does not implement ``SELECT ... FOR UPDATE`` or the Postgres flavour of
``ON CONFLICT DO NOTHING``. These tests run the same code on Postgres. They are skipped unless OPD_TEST_PG_URL is
set (CI provides a Postgres service container; locally:
``docker run -d --rm --name opdpg -p 55432:5432 -e POSTGRES_PASSWORD=test postgres:16-alpine`` and
``OPD_TEST_PG_URL=postgresql+psycopg://postgres:test@127.0.0.1:55432/postgres``).
"""

import os
import threading

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from opd.serving.outbox import Outbox
from opd.serving.store import DuplicateOutcome, Store, metadata, online_state, outcomes, prediction_log

pytestmark = [pytest.mark.postgres,
              pytest.mark.skipif(not os.environ.get("OPD_TEST_PG_URL"), reason="OPD_TEST_PG_URL not set")]


@pytest.fixture()
def store():
    instance = Store(os.environ["OPD_TEST_PG_URL"])
    assert instance.engine.dialect.name == "postgresql"
    with instance.engine.begin() as conn:                         # start every test from empty tables
        for table in reversed(metadata.sorted_tables):
            conn.execute(table.delete())
    yield instance
    instance.engine.dispose()


def record(request_id: str) -> dict:
    return {"request_id": request_id, "created_at": "2026-11-27T10:00:00Z",
            "inputs": {"patients_ahead": 40}, "wing": "Old Wing", "p10": 50.0, "p50": 60.0, "p90": 70.0,
            "estimate": 62.0, "p10_raw": 48.0, "p50_raw": 58.0, "p90_raw": 68.0, "bias_minutes": 0.0,
            "model_version": "test", "model_kind": "hybrid"}


def count(store: Store, table) -> int:
    with store.engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(table)).scalar())


def run_threads(target, n: int) -> None:
    barrier = threading.Barrier(n)

    def wrapped(i: int) -> None:
        barrier.wait()
        target(i)

    threads = [threading.Thread(target=wrapped, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]


def test_concurrent_update_bias_loses_no_update(store):
    """8 threads x 5 updates on one wing: the row lock must serialise them, so n ends at exactly 40."""
    def work(_: int) -> None:
        for _ in range(5):
            store.update_bias("Old Wing", 3.0, 0.1, 60.0)

    run_threads(work, 8)
    with store.engine.connect() as conn:
        n = conn.execute(select(online_state.c.n).where(online_state.c.key == "bias:Old Wing")).scalar()
    assert n == 40


def test_concurrent_duplicate_feedback_records_one_outcome(store):
    results: list[str] = []

    def work(i: int) -> None:
        try:
            store.record_feedback("dup-request-001", 80.0 + i, wing="Old Wing", error=2.0, lam=0.1, cap=60.0, score=1.0)
            results.append("ok")
        except DuplicateOutcome:
            results.append("duplicate")

    run_threads(work, 2)
    assert sorted(results) == ["duplicate", "ok"]
    assert count(store, outcomes) == 1 and len(store.recent_conformal_scores(10)) == 1
    with store.engine.connect() as conn:
        assert conn.execute(select(online_state.c.n).where(online_state.c.key == "bias:Old Wing")).scalar() == 1


def test_insert_ignore_is_idempotent_on_postgres(store):
    store.log_prediction(record("ignore-req-001"))
    store.log_prediction(record("ignore-req-001"), ignore_duplicates=True)      # ON CONFLICT DO NOTHING, no error
    assert count(store, prediction_log) == 1
    with pytest.raises(IntegrityError):                                             # the plain insert still refuses a duplicate
        store.log_prediction(record("ignore-req-001"))


def test_failed_feedback_leaves_nothing_half_done_on_postgres(store, monkeypatch):
    from opd.serving import store as store_module

    original = store_module.insert

    def failing(table, *args, **kwargs):
        if table is store_module.conformal_scores:
            raise RuntimeError("simulated failure on the last statement")
        return original(table, *args, **kwargs)

    monkeypatch.setattr(store_module, "insert", failing)
    with pytest.raises(RuntimeError):
        store.record_feedback("atomic-req-0001", 70.0, wing="Old Wing", error=1.0, lam=0.1, cap=60.0, score=1.0)
    monkeypatch.setattr(store_module, "insert", original)
    assert count(store, outcomes) == 0 and store.bias_map() == {}


def test_outbox_replay_is_idempotent_on_postgres(store, tmp_path):
    outbox = Outbox(tmp_path / "outbox.jsonl")
    for i in range(3):
        outbox.append(record(f"outbox-req-00{i}"))
    send = lambda r: store.log_prediction(r, ignore_duplicates=True)  # noqa: E731
    assert outbox.replay(send) == 3 and count(store, prediction_log) == 3 and outbox.pending() == 0
    for i in range(3):                                                           # the same records again (a crash mid-replay)
        outbox.append(record(f"outbox-req-00{i}"))
    assert outbox.replay(send) == 3 and count(store, prediction_log) == 3        # still 3 rows
