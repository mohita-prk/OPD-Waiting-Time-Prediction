"""Concurrent schema creation on a FRESH Postgres database (defect found in the V4 container tests).

Two API replicas starting at the same time on an empty database both ran ``metadata.create_all``; one hit
``UniqueViolation ... pg_type_typname_nsp_index`` (a duplicate-object error) and only recovered at the next supervisor
pass. ``Store.__init__`` now serialises the table creation with a Postgres advisory lock. These tests start
N Stores at once on a brand-new database, 20 times, each on its own new database.

Skipped unless OPD_TEST_PG_URL is set (see tests/integration/test_postgres.py for the throwaway container).
"""

import os
import threading
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from opd.serving.store import Store, metadata

pytestmark = [pytest.mark.postgres,
              pytest.mark.skipif(not os.environ.get("OPD_TEST_PG_URL"), reason="OPD_TEST_PG_URL not set")]

CONCURRENT_STORES = 8
FRESH_DATABASES = 20


@pytest.fixture()
def admin():
    engine = create_engine(os.environ["OPD_TEST_PG_URL"], isolation_level="AUTOCOMMIT")
    yield engine
    engine.dispose()


def fresh_database(admin) -> tuple[str, str]:
    name = f"opd_race_{uuid.uuid4().hex[:12]}"
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    return name, make_url(os.environ["OPD_TEST_PG_URL"]).set(database=name).render_as_string(hide_password=False)


def drop_database(admin, name: str) -> None:
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def start_stores_at_once(url: str, n: int) -> tuple[list[Store], list[BaseException]]:
    stores: list[Store] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(n)
    lock = threading.Lock()

    def work() -> None:
        barrier.wait()
        try:
            store = Store(url)
            with lock:
                stores.append(store)
        except BaseException as error:  # noqa: BLE001 - the test counts every failure
            with lock:
                errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return stores, errors


def tables_in_database(url: str) -> list[str]:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:       # pg_class rows, so a duplicated relation would show up twice
            rows = conn.execute(text(
                "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = 'public' AND c.relkind = 'r' ORDER BY 1")).all()
        return [r[0] for r in rows]
    finally:
        engine.dispose()


def test_concurrent_store_initialisation_on_a_fresh_database_is_safe_on_20_fresh_databases(admin):
    failures: list[str] = []
    for round_number in range(FRESH_DATABASES):
        name, url = fresh_database(admin)
        try:
            stores, errors = start_stores_at_once(url, CONCURRENT_STORES)
            failures += [f"db {round_number}: {type(e).__name__}: {str(e).splitlines()[0]}" for e in errors]
            assert len(stores) + len(errors) == CONCURRENT_STORES
            expected = sorted(table.name for table in metadata.sorted_tables)
            assert tables_in_database(url) == expected, f"db {round_number}: tables missing or duplicated"
            for store in stores:
                store.engine.dispose()
        finally:
            drop_database(admin, name)
    assert failures == [], "\n".join(failures)


def test_initialising_again_on_an_existing_database_changes_nothing(admin):
    name, url = fresh_database(admin)
    try:
        first = Store(url)
        before = tables_in_database(url)
        second = Store(url)
        assert tables_in_database(url) == before == sorted(table.name for table in metadata.sorted_tables)
        first.engine.dispose()
        second.engine.dispose()
    finally:
        drop_database(admin, name)
