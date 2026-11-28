"""Latency and throughput benchmark against a running API.

    python -m opd.cli.loadtest --url http://127.0.0.1:8000 [--out results/benchmarks/latency.json]
    python -m opd.cli.loadtest --start-local          # start a local server on a throwaway database

Each request is a realistic /predict call (random inputs from the training ranges). Sequential
and concurrent runs are measured separately; the concurrent run shows throughput.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from opd.config import project_root

DEPARTMENTS = ["General", "Orthopaedics", "Paediatrics"]
WINGS = ["Old Wing", "New Wing", "Annexe"]


def random_body(rng: random.Random) -> dict:
    return {"patients_ahead": rng.randint(0, 110), "doctors_on_duty": rng.randint(1, 10),
            "arrival_hour": rng.randint(8, 17), "avg_consult_min": round(rng.uniform(4, 20), 1),
            "lab_tests_pending": rng.randint(0, 40), "distance_km": round(rng.uniform(0.5, 40), 1),
            "department": rng.choice(DEPARTMENTS), "wing": rng.choice(WINGS)}


def percentiles(values: list[float]) -> dict[str, float]:
    array = np.array(values)
    return {"mean": float(array.mean()), "p50": float(np.percentile(array, 50)),
            "p95": float(np.percentile(array, 95)), "p99": float(np.percentile(array, 99)),
            "max": float(array.max())}


def one_call(client: httpx.Client, body: dict) -> tuple[float, int]:
    start = time.perf_counter()
    response = client.post("/predict", json=body)
    return (time.perf_counter() - start) * 1000, response.status_code


def run(url: str, requests: int, concurrency: int) -> dict:
    rng = random.Random(7)
    bodies = [random_body(rng) for _ in range(requests)]
    with httpx.Client(base_url=url, timeout=60) as client:
        for body in bodies[:20]:                       # warm-up (not measured)
            one_call(client, body)
        sequential = [one_call(client, body) for body in bodies]

    def worker(chunk: list[dict]) -> list[tuple[float, int]]:
        with httpx.Client(base_url=url, timeout=60) as own:
            return [one_call(own, body) for body in chunk]

    chunks = [bodies[i::concurrency] for i in range(concurrency)]
    start = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        results = [item for part in pool.map(worker, chunks) for item in part]
    elapsed = time.perf_counter() - start
    return {
        "requests_sequential": requests,
        "sequential_ms": percentiles([ms for ms, _ in sequential]),
        "sequential_errors": sum(1 for _, code in sequential if code != 200),
        "concurrency": concurrency,
        "concurrent_ms": percentiles([ms for ms, _ in results]),
        "concurrent_errors": sum(1 for _, code in results if code != 200),
        "throughput_rps": len(results) / elapsed,
    }


def memory_mb(pid: int) -> float | None:
    try:
        import psutil

        root = psutil.Process(pid)
        # on Windows the venv python.exe is a launcher; the real server is its child
        total = sum(p.memory_info().rss for p in [root, *root.children(recursive=True)])
        return round(total / 1024 / 1024, 1)
    except Exception:  # noqa: BLE001 - psutil is optional
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", default="results/benchmarks/latency.json")
    parser.add_argument("--start-local", action="store_true")
    parser.add_argument("--label", default="local uvicorn")
    args = parser.parse_args()

    server, extra = None, {}
    if args.start_local:
        tmp = tempfile.mkdtemp(prefix="opd-load-")
        env = {**os.environ, "DATABASE_URL": f"sqlite:///{(Path(tmp) / 'load.db').as_posix()}"}
        started = time.perf_counter()
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api.main:app", "--port", "8020",
                                   "--log-level", "warning"], cwd=project_root(), env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        args.url = "http://127.0.0.1:8020"
        while time.perf_counter() - started < 90:
            try:
                if httpx.get(args.url + "/ready", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.3)
        extra["startup_to_ready_seconds"] = round(time.perf_counter() - started, 2)
    try:
        result = {"target": args.label, **extra, **run(args.url, args.requests, args.concurrency)}
        if server is not None:
            result["server_memory_mb"] = memory_mb(server.pid)
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=20)
    out = project_root() / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
