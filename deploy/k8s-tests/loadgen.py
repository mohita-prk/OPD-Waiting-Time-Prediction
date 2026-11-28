"""Load generator for the Kubernetes experiments. Standard library only.

N threads POST one fixed, valid payload to a URL for D seconds, then print ONE JSON line:
  {"ok", "failed", "errors_by_type", "started_utc", "ended_utc", "p50_ms", "max_ms"}
It runs inside a pod (mounted from a ConfigMap) so the host's port proxy is not part of the measurement.

Settings: command-line flags, or the environment variables OPD_LOADGEN_URL / _THREADS / _DURATION.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

DEFAULT_URL = "http://opd-pulse-api.opd.svc/predict"
PAYLOAD = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}
REQUEST_TIMEOUT_S = 5.0


def one_request(url: str, body: bytes) -> tuple[bool, float, str | None]:
    """Send one request. Returns (success, elapsed_ms, error_type)."""
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            response.read()
        return True, (time.perf_counter() - started) * 1000, None
    except urllib.error.HTTPError as error:
        return False, (time.perf_counter() - started) * 1000, f"HTTP {error.code}"
    except Exception as error:  # connection refused, reset, timeout, DNS ...
        return False, (time.perf_counter() - started) * 1000, type(error).__name__


def summarise(results: list[tuple[bool, float, str | None]], started: datetime, ended: datetime) -> dict:
    """Turn raw per-request results into the single summary record."""
    errors: dict[str, int] = {}
    for success, _, error in results:
        if not success:
            errors[error or "unknown"] = errors.get(error or "unknown", 0) + 1
    latencies = [ms for success, ms, _ in results if success]
    return {
        "ok": sum(1 for success, _, _ in results if success),
        "failed": sum(1 for success, _, _ in results if not success),
        "errors_by_type": errors,
        "started_utc": started.isoformat(timespec="seconds"),
        "ended_utc": ended.isoformat(timespec="seconds"),
        "p50_ms": round(statistics.median(latencies)) if latencies else None,
        "max_ms": round(max(latencies)) if latencies else None,
    }


def run(url: str, threads: int, duration_s: float) -> dict:
    body = json.dumps(PAYLOAD).encode()
    results: list[tuple[bool, float, str | None]] = []
    lock = threading.Lock()
    started = datetime.now(timezone.utc)
    deadline = time.monotonic() + duration_s

    def worker() -> None:
        while time.monotonic() < deadline:
            outcome = one_request(url, body)
            with lock:
                results.append(outcome)
            if not outcome[0]:
                time.sleep(0.05)          # do not spin on a refused connection

    pool = [threading.Thread(target=worker) for _ in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    return summarise(results, started, datetime.now(timezone.utc))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("OPD_LOADGEN_URL", DEFAULT_URL))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OPD_LOADGEN_THREADS", "4")))
    parser.add_argument("--duration", type=float, default=float(os.environ.get("OPD_LOADGEN_DURATION", "60")))
    args = parser.parse_args()
    print(json.dumps(run(args.url, args.threads, args.duration)), flush=True)


if __name__ == "__main__":
    main()
