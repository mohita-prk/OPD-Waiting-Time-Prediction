"""Helpers for the S6 tests (monitor, canary, shadow, rollback): model directories under a chosen version, hand-made frames."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from opd.registry import manifest as manifest_io

REQUEST = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.0, "department": "General", "wing": "New Wing", "visit_date": None}


def copy_model_dir(source: Path, target: Path, version: str) -> Path:
    """Copy a model directory and give the copy another manifest version (the manifest holds no hash of itself, so the
    copy still loads and passes its integrity checks)."""
    shutil.copytree(source, target)
    path = target / manifest_io.MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = version
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return target


def stamp(index: int, start: str = "2026-10-01T00:00:00Z") -> str:
    """A distinct, ordered timestamp per index (one second apart)."""
    base = datetime.fromisoformat(start.replace("Z", "+00:00"))
    return (base + timedelta(seconds=index)).strftime("%Y-%m-%dT%H:%M:%SZ")


def monitor_rows(n: int, *, inside: int | None = None, version: str = "v1", arm: str | None = None,
                 department: str = "General", wing: str = "Old Wing", site: str | None = None, estimate: float = 50.0,
                 actual: float = 50.0, answered: int | None = None, start: int = 0, kind: str = "hybrid",
                 under: int = 0, prefix: str | None = None) -> pd.DataFrame:
    """``n`` served predictions; the first ``answered`` (default all) have an outcome, ``inside`` of the answered ones lie in
    the range (default all), and ``under`` of the answered ones are told 15+ minutes too short. Timestamps are
    ``start + i`` seconds so windows are well defined. Estimate = actual unless ``under`` (then the estimate is 20)."""
    answered = n if answered is None else answered
    inside = answered if inside is None else inside
    prefix = prefix or f"{version}-{arm}-{department}-{wing}-{start}"
    records = []
    for i in range(n):
        has = i < answered
        is_inside = i < inside
        is_under = i < under
        output = {"arm": arm, "model_version": version} if arm else {}
        inputs = {"department": department, "wing": wing, "v4_output": output}
        if site:
            inputs["site"] = site
        records.append({
            "request_id": f"{prefix}-{i:05d}", "created_at": stamp(start + i), "inputs": json.dumps(inputs),
            "wing": wing, "p10": 40.0, "p90": 60.0 if is_inside else 45.0 if has else 60.0,
            "estimate": 20.0 if is_under else estimate, "model_version": version, "model_kind": kind,
            "actual_wait_min": actual if has else np.nan,
            "outcome_at": stamp(start + i + 1) if has else None,
        })
    return pd.DataFrame(records)
