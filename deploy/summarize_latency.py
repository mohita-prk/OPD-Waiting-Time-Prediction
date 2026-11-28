"""Summarise the interleaved v2 vs v3 latency runs (results/benchmarks/runs/*.json) into latency_ab.{json,md}.

    python deploy/summarize_latency.py

Median and range over the repetitions of each version. The runs were taken on one busy desktop machine, so only the
side-by-side comparison of v2 and v3 taken in the same hour is meaningful, not an absolute figure.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "results" / "benchmarks" / "runs"
OUT = RUNS.parent
METRICS = {
    "startup_to_ready_seconds": ("Startup to ready (s)", lambda d: d["startup_to_ready_seconds"], "{:.1f}"),
    "sequential_p50_ms": ("One client: median (ms)", lambda d: d["sequential_ms"]["p50"], "{:.0f}"),
    "sequential_p95_ms": ("One client: p95 (ms)", lambda d: d["sequential_ms"]["p95"], "{:.0f}"),
    "concurrent_p50_ms": ("8 clients: median (ms)", lambda d: d["concurrent_ms"]["p50"], "{:.0f}"),
    "concurrent_p95_ms": ("8 clients: p95 (ms)", lambda d: d["concurrent_ms"]["p95"], "{:.0f}"),
    "throughput_rps": ("8 clients: throughput (req/s)", lambda d: d["throughput_rps"], "{:.1f}"),
    "memory_mb": ("Server memory (MB)", lambda d: d["server_memory_mb"], "{:.0f}"),
}


def main() -> None:
    summary: dict = {}
    for version in ("v2", "v3"):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob(f"{version}_run*.json"))]
        errors = sum(d["sequential_errors"] + d["concurrent_errors"] for d in runs)
        summary[version] = {"runs": len(runs), "errors": errors}
        for key, (_, getter, _) in METRICS.items():
            values = [getter(d) for d in runs]
            summary[version][key] = {"median": statistics.median(values), "min": min(values), "max": max(values),
                                     "values": values}
    (OUT / "latency_ab.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# Latency: original v2 code vs current v3 code, same machine, interleaved", "",
             "Three runs of each (400 sequential requests, then 400 requests from 8 concurrent clients, local uvicorn, "
             "throwaway SQLite database), alternating v2, v3, v2, v3... within one hour. Each cell: median (min-max). "
             "The machine was a busy desktop (browser and chat apps running), so compare the columns, not the absolute numbers.", "",
             "| Measure | v2 (before) | v3 (now) |", "|---|---|---|"]
    for key, (label, _, fmt) in METRICS.items():
        cells = []
        for version in ("v2", "v3"):
            m = summary[version][key]
            cells.append(f"{fmt.format(m['median'])} ({fmt.format(m['min'])}-{fmt.format(m['max'])})")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    lines += ["", f"Failed requests: v2 {summary['v2']['errors']}, v3 {summary['v3']['errors']} "
              f"(over {summary['v2']['runs']} and {summary['v3']['runs']} runs).", ""]
    (OUT / "latency_ab.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
