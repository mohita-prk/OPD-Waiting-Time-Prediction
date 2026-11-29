"""End-to-end rehearsal: replay the July surge through the real API server.

    python -m opd.cli.simulate [--out results/e2e] [--port 8010]

A model is trained on January-May and calibrated on June, so it has never seen the surge. The
real API (uvicorn) is started on a throwaway database and receives every July patient as
a /predict call; the real wait is sent to /feedback five patients later. Afterwards the live
metrics, the shadow report, the drift check on the logged inputs and the retraining decision are
collected: the whole loop request -> prediction -> feedback -> monitoring -> retraining policy.
August is not replayed: it is reserved for the final test (docs/EVALUATION_PROTOCOL.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import httpx
import pandas as pd

from opd.cli.benchmark import configure_from_champion
from opd.cli.drift import logged_inputs
from opd.cli.report import chart_replay
from opd.cli.train import CALIBRATION_FILE, fit_final, held_out_predictions
from opd.config import load_config, project_root
from opd.data.schema import NUMERIC_FEATURES
from opd.evaluation.backtest import ProtocolError, prepare_frame
from opd.monitoring.drift import drift_report
from opd.monitoring.retrain_policy import should_retrain
from opd.registry import manifest as manifest_io

FEEDBACK_DELAY_ROWS = 5
BODY_FIELDS = ("patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min",
               "lab_tests_pending", "distance_km", "department", "wing")


def build_models(frame: pd.DataFrame, cfg: dict, directory: Path, calibration_month: int) -> None:
    cfg["evaluation"]["last_test_month"] = calibration_month
    fitted = fit_final(frame, cfg, cfg["features"]["use_calendar"])
    ranges = manifest_io.feature_ranges(fitted["train"], list(NUMERIC_FEATURES))
    for name, model, fallback in (("champion", fitted["hybrid"], fitted["glm"]),
                                  ("challenger", fitted["plain"], None)):
        target = directory / name
        target.mkdir(parents=True, exist_ok=True)
        held_out_predictions(model, fitted["held_out"], cfg).to_csv(target / CALIBRATION_FILE, index=False)
        manifest_io.write_model_dir(
            target, model, kind=model.kind, version=f"sim-{name}", data_sha256="simulation",
            metrics={}, ranges=ranges, calibration=CALIBRATION_FILE, fallback_model=fallback)


def wait_until_ready(client: httpx.Client, seconds: float = 60.0) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if client.get("/ready").status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise RuntimeError("API did not become ready")


def request_body(row: pd.Series) -> dict:
    body = {name: row[name] for name in BODY_FIELDS}
    for name in ("patients_ahead", "doctors_on_duty", "arrival_hour", "lab_tests_pending"):
        body[name] = int(round(float(body[name])))
    for name in ("avg_consult_min", "distance_km"):
        body[name] = float(body[name])
    body["visit_date"] = str(row["date"])
    return body


def replay(client: httpx.Client, live: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    pending: deque[tuple[int, str, float]] = deque()
    correction = {"Old Wing": 0.0, "New Wing": 0.0, "Annexe": 0.0}

    def release(upto: int) -> None:
        while pending and pending[0][0] <= upto:
            j, request_id, actual = pending.popleft()
            result = client.post("/feedback", json={"request_id": request_id, "actual_wait_min": actual})
            result.raise_for_status()
            correction[rows[j]["wing"]] = result.json()["wing_correction_minutes"]

    for i, (_, row) in enumerate(live.iterrows()):
        release(i - FEEDBACK_DELAY_ROWS)
        response = client.post("/predict", json=request_body(row))
        response.raise_for_status()
        shown = response.json()
        actual = float(row["wait_min"])
        rows.append({"i": i, "date": row["date"], "wing": row["wing"], "patients_ahead": row["patients_ahead"],
                     "actual": actual, "estimate": shown["estimate"], "low": shown["range"]["low"],
                     "high": shown["range"]["high"], "median": shown["median"],
                     "warnings": len(shown["warnings"]), "wing_correction": correction[row["wing"]],
                     "latency_ms": response.elapsed.total_seconds() * 1000})
        pending.append((i, shown["request_id"], actual))
    release(len(live))
    return pd.DataFrame(rows)


def summarise(replay_frame: pd.DataFrame) -> dict:
    inside = (replay_frame["actual"] >= replay_frame["low"]) & (replay_frame["actual"] <= replay_frame["high"])
    error = replay_frame["estimate"] - replay_frame["actual"]
    half = len(replay_frame) // 2

    def block(frame: pd.DataFrame) -> dict:
        err = frame["estimate"] - frame["actual"]
        ok = (frame["actual"] >= frame["low"]) & (frame["actual"] <= frame["high"])
        return {"n": int(len(frame)), "mae": float(err.abs().mean()), "bias": float(err.mean()),
                "coverage": float(ok.mean()), "told_too_short": float((err < -15).mean())}

    return {
        "overall": block(replay_frame),
        "first_half": block(replay_frame.iloc[:half]),
        "second_half": block(replay_frame.iloc[half:]),
        "new_wing_first_half": block(replay_frame.iloc[:half][replay_frame.iloc[:half]["wing"] == "New Wing"]),
        "new_wing_second_half": block(replay_frame.iloc[half:][replay_frame.iloc[half:]["wing"] == "New Wing"]),
        "final_wing_corrections": replay_frame.groupby("wing")["wing_correction"].last().to_dict(),
        "requests_with_out_of_range_warning": int((replay_frame["warnings"] > 0).sum()),
        "latency_ms": {"p50": float(replay_frame["latency_ms"].quantile(0.5)),
                       "p95": float(replay_frame["latency_ms"].quantile(0.95))},
        "mae_all_rows": float(error.abs().mean()), "coverage_all_rows": float(inside.mean()),
    }


def drift_summary(drift: dict) -> dict:
    """The drift fields kept in the replay summary. Numeric features carry PSI and out-of-range shares; the
    categorical ones (wing, department) have only a chi-squared p-value, so every lookup is optional."""
    features = drift["features"]
    return {"status": drift["status"], "alert_features": drift["alert_features"],
            "drifted_features": drift["drifted_features"],
            "p_adjusted": {f: round(r["p_adjusted"], 4) for f, r in features.items() if r.get("p_adjusted") is not None},
            "psi": {f: round(r["psi"], 3) for f, r in features.items() if r.get("psi") is not None},
            "out_of_range": {f: round(r["out_of_range"], 3) for f, r in features.items()
                             if r.get("out_of_range") is not None}}


def run(out_dir: Path, port: int, train_through: int = 5) -> dict:
    root = project_root()
    cfg = configure_from_champion(load_config(root), root)
    frame = pd.read_csv(root / cfg["paths"]["work_dir"] / "labelled.csv")
    data = prepare_frame(frame)
    live_month = train_through + 2                      # the month after the calibration month
    if live_month >= cfg["evaluation"]["final_test_month"]:
        raise ProtocolError(f"the live replay may not read month {live_month}: it is reserved for the final test")
    live = data[data["_month"] == live_month].reset_index(drop=True)
    reference = data[data["_month"] <= train_through]

    with tempfile.TemporaryDirectory(prefix="opd-sim-", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        build_models(frame, cfg, work, calibration_month=train_through + 1)
        database_url = f"sqlite:///{(work / 'sim.db').as_posix()}"
        staff_key = secrets.token_urlsafe(24)               # a throwaway key for the throwaway server
        env = {**os.environ, "OPD_MODEL_DIR": str(work / "champion"), "OPD_SHADOW_DIR": str(work / "challenger"),
               "DATABASE_URL": database_url, "OPD_OUTBOX": str(work / "outbox.jsonl"),
               "OPD_API_KEY_SHA256": hashlib.sha256(staff_key.encode()).hexdigest()}
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.api.main:app", "--port", str(port), "--log-level", "warning"],
            cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30,
                              headers={"X-API-Key": staff_key}) as client:
                wait_until_ready(client)
                replay_frame = replay(client, live)
                live_metrics = client.get("/metrics").json()
                shadow = client.get("/shadow").json()
                model_info = client.get("/model").json()
            current = logged_inputs(database_url)
        finally:
            server.terminate()
            server.wait(timeout=20)

    drift = drift_report(reference, current, cfg)
    decision = should_retrain(drift, live_metrics, cfg)
    summary = {
        "setup": {"trained_months": f"Jan-{['', 'Jan', 'Feb', 'Mar', 'Apr', 'May'][train_through]}",
                  "calibration_month": "Jun", "replayed": "Jul", "requests": int(len(live)),
                  "feedback_delay_rows": FEEDBACK_DELAY_ROWS},
        "replay": summarise(replay_frame),
        "live_metrics_endpoint": live_metrics,
        "shadow_report": shadow,
        "model": {k: model_info[k] for k in ("version", "kind", "conformal_margin_minutes")},
        "drift_on_logged_inputs": drift_summary(drift),
        "retraining_decision": decision.as_dict(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_frame.to_csv(out_dir / "replay.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    chart_replay(replay_frame, root / "results" / "charts")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/e2e")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    summary = run(project_root() / args.out, args.port)
    print(json.dumps({k: summary[k] for k in ("setup", "replay", "drift_on_logged_inputs",
                                                "retraining_decision")}, indent=2, default=float))


if __name__ == "__main__":
    main()
