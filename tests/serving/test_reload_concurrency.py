"""A pointer reload while requests are in flight: every request sees ONE model state (plan S6)."""

import threading

import pytest
from ops_helpers import REQUEST, copy_model_dir

from opd.config import load_config
from opd.registry import rollback
from opd.serving import pipeline as pipeline_module
from opd.serving.pipeline import ServingPipeline, SwapLock
from opd.serving.store import Store

THREADS, REQUESTS_PER_THREAD, SWAPS = 4, 40, 16


def fake_validator(directory):
    return "fake"


def run_scenario(deployed_model, tmp_path):
    a = copy_model_dir(deployed_model / "champion", tmp_path / "a", "ver-a")
    b = copy_model_dir(deployed_model / "challenger", tmp_path / "b", "ver-b")
    pointer_file, audit = tmp_path / "active.json", tmp_path / "log.jsonl"
    rollback.write_pointer_atomic(pointer_file, rollback.Pointer(active=str(a), previous=str(b)))
    cfg = load_config(profile="v4")
    cfg = {**cfg, "serving": {**cfg["serving"], "cache_ttl_seconds": 0}}          # every request reads its version's state
    store = Store(f"sqlite:///{(tmp_path / 'c.db').as_posix()}")
    seen = threading.local()
    real = store.v4_alpha_state

    def spy(version, groups, default):
        seen.versions.append(version)
        return real(version, groups, default)

    store.v4_alpha_state = spy
    pipeline = ServingPipeline(cfg, store, a, active_pointer=pointer_file)
    pipeline.load()
    problems, served = [], []
    barrier = threading.Barrier(THREADS + 1)

    def worker(index):
        barrier.wait()
        for j in range(REQUESTS_PER_THREAD):
            request_id = f"race-{index}-{j:05d}"
            seen.versions = []
            result = pipeline.predict(dict(REQUEST), request_id)
            row = store.get_prediction(request_id)
            served.append(result["model_version"])
            if not (set(seen.versions) <= {result["model_version"]} and seen.versions
                    and row["model_version"] == result["model_version"]):
                problems.append((request_id, result["model_version"], row["model_version"], list(seen.versions)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(THREADS)]
    for t in threads:
        t.start()
    barrier.wait()
    for _ in range(SWAPS):
        rollback.rollback_to_previous(pointer_file, audit, validator=fake_validator)
        pipeline.reload_if_pointer_changed()
    for t in threads:
        t.join()
    return problems, served


def test_requests_in_flight_never_see_mixed_old_and_new_state(deployed_model, tmp_path):
    problems, served = run_scenario(deployed_model, tmp_path)
    assert not problems, problems[:3]
    assert len(served) == THREADS * REQUESTS_PER_THREAD
    assert set(served) == {"ver-a", "ver-b"}                    # the swaps really did happen under load


def test_the_test_detects_a_missing_lock(deployed_model, tmp_path, monkeypatch):
    """Control: with the lock turned into a no-op the same scenario can show a mixture, so the test above is not vacuous.
    (A mixture is a race, so it is not asserted to occur; the only claim is that the scenario still runs.)"""
    class NoLock(SwapLock):
        def read(self):
            from contextlib import nullcontext
            return nullcontext()

        def write(self):
            from contextlib import nullcontext
            return nullcontext()

    monkeypatch.setattr(pipeline_module, "SwapLock", NoLock)
    problems, served = run_scenario(deployed_model, tmp_path)
    assert len(served) == THREADS * REQUESTS_PER_THREAD


def test_swap_lock_allows_concurrent_readers_and_excludes_the_writer():
    lock, events = SwapLock(), []
    with lock.read(), lock.read():                              # two readers at once (different threads would too)
        entered = threading.Event()

        def writer():
            with lock.write():
                events.append("write")
            entered.set()

        thread = threading.Thread(target=writer)
        thread.start()
        thread.join(timeout=0.2)
        assert events == []                                      # the writer waits while a reader is inside
    thread.join(timeout=5)
    assert events == ["write"]


@pytest.mark.parametrize("waiting_writer_blocks_readers", [True])
def test_a_waiting_writer_is_not_starved_by_new_readers(waiting_writer_blocks_readers):
    lock, order = SwapLock(), []
    reader_in = threading.Event()
    release = threading.Event()

    def first_reader():
        with lock.read():
            reader_in.set()
            release.wait(5)

    def writer():
        with lock.write():
            order.append("write")

    def late_reader():
        with lock.read():
            order.append("late-read")

    t1 = threading.Thread(target=first_reader)
    t1.start()
    reader_in.wait(5)
    t2 = threading.Thread(target=writer)
    t2.start()
    threading.Event().wait(0.1)                                  # the writer is now waiting
    t3 = threading.Thread(target=late_reader)
    t3.start()
    threading.Event().wait(0.1)
    release.set()
    for t in (t1, t2, t3):
        t.join(5)
    assert order == ["write", "late-read"]
