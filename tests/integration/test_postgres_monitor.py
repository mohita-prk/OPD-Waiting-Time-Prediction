"""S6 monitor and challenger-log queries on a real Postgres. Skipped unless OPD_TEST_PG_URL is set."""

import os

import pytest
from sqlalchemy import select

from opd.config import load_config
from opd.serving.live_monitor import v4_monitor
from opd.serving.store import Store, challenger_log_v4, metadata

pytestmark = [pytest.mark.postgres,
              pytest.mark.skipif(not os.environ.get("OPD_TEST_PG_URL"), reason="OPD_TEST_PG_URL not set")]


@pytest.fixture()
def store():
    instance = Store(os.environ["OPD_TEST_PG_URL"])
    with instance.engine.begin() as conn:
        for table in reversed(metadata.sorted_tables):
            conn.execute(table.delete())
    yield instance
    instance.engine.dispose()


def test_monitor_rows_and_the_challenger_log_work_on_postgres(store):
    for i in range(35):
        rid = f"pg-mon-{i:05d}"
        store.log_prediction({
            "request_id": rid, "created_at": f"2026-11-27T10:{i:02d}:00Z",
            "inputs": {"department": "General", "wing": "Old Wing", "v4_output": {}}, "wing": "Old Wing",
            "p10": 40.0, "p50": 50.0, "p90": 60.0, "estimate": 52.0, "p10_raw": 40.0, "p50_raw": 50.0,
            "p90_raw": 60.0, "bias_minutes": 0.0, "model_version": "pg-1", "model_kind": "hybrid"})
        store.record_outcome(rid, 50.0)
        store.log_challenger_v4(rid, "pg-2", "hybrid", 41.0, 49.0, 61.0, 53.0)
        store.log_challenger_v4(rid, "pg-2", "hybrid", 41.0, 49.0, 61.0, 53.0)       # a replay is ignored, not an error
    result = v4_monitor(store, load_config(profile="v4"))
    assert result["versions"][0]["n"] == 35 and result["versions"][0]["coverage"] == 1.0
    assert len(store.shadow_joined_v4()) == 35
    with store.engine.connect() as conn:
        assert len(conn.execute(select(challenger_log_v4)).all()) == 35
