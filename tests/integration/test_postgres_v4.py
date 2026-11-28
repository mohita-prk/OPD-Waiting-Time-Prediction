"""V4 calibration tables and state on a real Postgres (same pattern as test_postgres.py).

Skipped unless OPD_TEST_PG_URL is set. The SQLite run of the same logic is tests/serving/test_v4_calibration_state.py.
"""

import os
import threading

import pytest
from sqlalchemy import func, select

from opd.serving.store import DuplicateOutcome, Store, aci_key, conformal_scores_v4, metadata, online_state

pytestmark = [pytest.mark.postgres,
              pytest.mark.skipif(not os.environ.get("OPD_TEST_PG_URL"), reason="OPD_TEST_PG_URL not set")]


@pytest.fixture()
def store():
    instance = Store(os.environ["OPD_TEST_PG_URL"])
    assert instance.engine.dialect.name == "postgresql"
    with instance.engine.begin() as conn:
        for table in reversed(metadata.sorted_tables):
            conn.execute(table.delete())
    yield instance
    instance.engine.dispose()


def payload(version, group, score, missed=False):
    return {"model_version": version, "group": group, "score": score,
            "aci": {"group": group, "alpha": 0.2, "gamma": 0.05, "missed": missed,
                    "alpha_t_min": 0.02, "alpha_t_max": 0.5}}


def feed(store, request_id, version="A", group="g1", score=0.3, missed=False):
    store.record_feedback(request_id, 30.0, wing="Old Wing", error=1.0, lam=0.1, cap=60.0, score=score,
                          v4=payload(version, group, score, missed))


def test_v4_table_is_created_and_scores_are_version_keyed(store):
    feed(store, "pg-v4-req-0001")
    assert store.v4_scores("A", None, 10) == [0.3] and store.v4_scores("B", None, 10) == []
    assert store.v4_alpha_state("B", ["g1"], 0.2) == {"g1": 0.2}


def test_concurrent_v4_feedback_loses_no_aci_update(store):
    barrier, errors = threading.Barrier(6), []

    def work(i):
        barrier.wait()
        for j in range(4):
            try:
                feed(store, f"pg-v4-conc-{i}-{j}", missed=bool(j % 2))
            except Exception as error:  # noqa: BLE001
                errors.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    with store.engine.connect() as conn:
        n = conn.execute(select(online_state.c.n).where(online_state.c.key == aci_key("A", "g1"))).scalar()
        count = conn.execute(select(func.count()).select_from(conformal_scores_v4)).scalar()
    assert n == 24 and count == 24


def test_bound_hits_are_counted_and_a_duplicate_is_refused(store):
    for i in range(20):
        feed(store, f"pg-v4-hit-{i:04d}", missed=True)
    assert store.v4_bound_hits("A", ["g1"])["g1"] > 10
    assert 0.02 <= store.v4_alpha_state("A", ["g1"], 0.2)["g1"] <= 0.5
    with pytest.raises(DuplicateOutcome):
        feed(store, "pg-v4-hit-0000")
    with store.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(conformal_scores_v4)).scalar() == 20
