"""Latency of the API in its container, with the database running and with the database stopped.

    python deploy/measure_container.py

Starts `db` and `api` from docker-compose.yml (a temporary .env with random credentials is created and removed again),
runs the load test three times, stops the database, waits until /ready reports it, runs the load test three more
times, then tears everything down. Raw runs go to results/benchmarks/runs/container_*.json; the summary to
results/benchmarks/latency_container.json (read by deploy/build_results_readme.py).
Same load as the local runs: 400 sequential requests, then 400 from 8 concurrent clients.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import statistics
import string
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "results" / "benchmarks" / "runs"
OUT = REPO / "results" / "benchmarks" / "latency_container.json"
URL = "http://127.0.0.1:8000"
REPEATS = 3


def sh(*args: str, check: bool = True) -> str:
    result = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=600)
    if check and result.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed: {result.stderr.strip()[:400]}")
    return (result.stdout + result.stderr).strip()


def ready() -> dict | None:
    try:
        with urllib.request.urlopen(URL + "/ready", timeout=3) as response:
            return json.loads(response.read())
    except Exception:  # noqa: BLE001
        return None


def wait_for(predicate, seconds: float, what: str) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(2)
    raise TimeoutError(f"timed out waiting for {what}")


def load_test(label: str, out: Path) -> dict:
    sh(sys.executable, "-m", "opd.cli.loadtest", "--url", URL, "--requests", "400", "--concurrency", "8",
       "--label", label, "--out", str(out))
    return json.loads(out.read_text(encoding="utf-8"))


def summarise(runs: list[dict]) -> dict:
    def stat(getter) -> dict:
        values = [getter(r) for r in runs]
        return {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values}

    return {"runs": len(runs), "errors": sum(r["sequential_errors"] + r["concurrent_errors"] for r in runs),
            "sequential_p50_ms": stat(lambda r: r["sequential_ms"]["p50"]),
            "sequential_p95_ms": stat(lambda r: r["sequential_ms"]["p95"]),
            "concurrent_p50_ms": stat(lambda r: r["concurrent_ms"]["p50"]),
            "concurrent_p95_ms": stat(lambda r: r["concurrent_ms"]["p95"]),
            "throughput_rps": stat(lambda r: r["throughput_rps"])}


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    env_file = REPO / ".env"
    created = not env_file.exists()
    if created:
        password = "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(24))
        key_hash = hashlib.sha256(secrets.token_urlsafe(32).encode()).hexdigest()
        env_file.write_text(f"POSTGRES_USER=opd\nPOSTGRES_PASSWORD={password}\nPOSTGRES_DB=opd\nOPD_API_KEY_SHA256={key_hash}\n",
                            encoding="utf-8")
    result: dict = {}
    try:
        sh("docker", "compose", "up", "-d", "--build", "db", "api")
        wait_for(lambda: (ready() or {}).get("database") == "ok", 180, "the API with a database")
        up = [load_test(f"container, database up, run {i}", RUNS / f"container_up_run{i}.json") for i in range(1, REPEATS + 1)]
        result["database_up"] = summarise(up)
        result["memory"] = sh("docker", "stats", "--no-stream", "--format", "{{.Name}}: {{.MemUsage}}").replace("\n", "; ")

        sh("docker", "compose", "stop", "db")
        wait_for(lambda: (ready() or {}).get("database") == "unavailable", 90, "the API to notice the database is down")
        down = [load_test(f"container, database stopped, run {i}", RUNS / f"container_down_run{i}.json")
                for i in range(1, REPEATS + 1)]
        result["database_down"] = summarise(down)
        result["note"] = ("Same machine and load as latency_ab.md. 'database_down' is the degraded mode: predictions are served "
                          "without live corrections and the log records go to the outbox.")
    finally:
        sh("docker", "compose", "down", "-v", check=False)
        if created and env_file.exists():
            env_file.unlink()
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "note"}, indent=2)[:1800])


if __name__ == "__main__":
    main()
