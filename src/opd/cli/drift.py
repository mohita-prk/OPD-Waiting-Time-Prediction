"""Drift check and retraining decision.

    python -m opd.cli.drift                              # September holdout vs the Jul-Aug reference
    python -m opd.cli.drift --reference-months 1 2 3 4 5 6    # ... vs the training months instead
    python -m opd.cli.drift --source database            # logged API inputs, plus live metrics

The reference is the labelled rows (features only) from ``monitoring.reference_months`` in
``config/data.yaml``, not the training rows. With ``--source database`` the live coverage from
the API's outcomes is passed to the retraining policy, so its coverage rule can fire.

Writes ``results/monitoring/drift_report.json``. The prediction log is read with plain SQL; only
the live metrics come from the serving package (imported lazily, database source only).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from opd.config import load_config, project_root
from opd.interfaces import TABLE_PREDICTION_LOG
from opd.monitoring.drift import drift_report, select_reference
from opd.monitoring.retrain_policy import should_retrain


def logged_inputs(database_url: str) -> pd.DataFrame:
    """Inputs of every prediction the API served, as a frame."""
    from sqlalchemy import create_engine

    engine = create_engine(database_url)
    try:
        log = pd.read_sql(f"SELECT inputs FROM {TABLE_PREDICTION_LOG}", engine)  # noqa: S608
    finally:
        engine.dispose()
    if log.empty:
        return pd.DataFrame()
    return pd.DataFrame([json.loads(text) for text in log["inputs"]])


def load_reference(cfg: dict, months: list[int]) -> pd.DataFrame:
    """Labelled rows from the given calendar months."""
    work = project_root() / cfg["paths"]["work_dir"]
    return select_reference(pd.read_csv(work / "labelled.csv"), months)


def database_live_metrics(database_url: str, cfg: dict) -> dict:
    """Live coverage / MAE from the API's recorded outcomes (same numbers as ``/metrics``)."""
    from opd.serving.live_monitor import live_metrics
    from opd.serving.store import Store

    store = Store(database_url)
    try:
        return live_metrics(store, cfg)
    finally:
        store.engine.dispose()


def run(source: str, out_dir: Path, live_metrics: dict | None = None,
        reference_months: list[int] | None = None, database_url: str | None = None) -> dict:
    root = project_root()
    cfg = load_config(root)
    months = [int(m) for m in (reference_months or cfg["monitoring"]["reference_months"])]
    reference = load_reference(cfg, months)
    if source == "holdout":
        current = pd.read_csv(root / cfg["paths"]["work_dir"] / "holdout_clean.csv")
    else:
        url = database_url or os.environ.get("DATABASE_URL", cfg["serving"]["default_database_url"])
        current = logged_inputs(url)
        if live_metrics is None:
            live_metrics = database_live_metrics(url, cfg)
    drift = drift_report(reference, current, cfg) if len(current) else {
        "status": "insufficient_data", "n_current": 0, "n_reference": int(len(reference)),
        "features": {}, "alert_features": [], "drifted_features": [], "psi_alert_features": [],
        "max_psi": 0.0}
    decision = should_retrain(drift, live_metrics, cfg)
    result = {"source": source, "reference": {"months": months, "n_rows": int(len(reference))},
              "drift": drift, "live_metrics": live_metrics, "decision": decision.as_dict()}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "drift_report.json").write_text(json.dumps(result, indent=2, default=float),
                                               encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["holdout", "database"], default="holdout")
    parser.add_argument("--out", default="results/monitoring")
    parser.add_argument("--reference-months", type=int, nargs="+", default=None,
                        help="calendar months of the labelled data used as reference "
                             "(default: monitoring.reference_months in config/data.yaml)")
    args = parser.parse_args()
    result = run(args.source, project_root() / args.out, reference_months=args.reference_months)
    print(json.dumps({"reference_months": result["reference"]["months"],
                      "status": result["drift"]["status"],
                      "alert_features": result["drift"]["alert_features"],
                      "retrain": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
