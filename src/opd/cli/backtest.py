"""Pipeline stage ``backtest``: score the physics baselines and the old models.

    python -m opd.cli.backtest [--out results/benchmarks]

Runs the decision backtest: select months only (April to July), never the final month. The full comparison
including the v2 hybrid model is ``opd.cli.benchmark``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from opd.config import load_config, project_root
from opd.evaluation.backtest import BacktestReport, decision_backtest
from opd.evaluation.candidates import PhysicsBaselineCandidate, legacy_factories


def report_to_json(report: BacktestReport) -> dict:
    return {"settings": report.settings, "pooled": report.pooled, "periods": report.periods,
            "legacy": report.legacy}


def save_report(report: BacktestReport, out_dir: Path, stem: str = "backtest") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.json").write_text(
        json.dumps(report_to_json(report), indent=2, default=float), encoding="utf-8")
    report.windows.to_csv(out_dir / f"{stem}_windows.csv", index=False)
    report.predictions.to_csv(out_dir / f"{stem}_predictions.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/benchmarks")
    args = parser.parse_args()
    root = project_root()
    cfg = load_config(root)
    frame = pd.read_csv(root / cfg["paths"]["work_dir"] / "labelled.csv")

    factories = legacy_factories(cfg)
    other = "erlang" if cfg["baseline"]["kind"] == "simple" else "simple"
    default = cfg["features"]["default_avg_consult_min"]
    factories[f"baseline_{other}"] = lambda: PhysicsBaselineCandidate(other, default)
    report = decision_backtest(factories, frame, cfg)
    save_report(report, root / args.out, "backtest_legacy")
    for name, pooled in report.pooled.items():
        print(f"{name:18s} MAE {pooled['mae']:6.2f}  bias {pooled['bias']:+6.2f}  "
              f"under-rate {pooled['underestimation_rate']:.1%}")


if __name__ == "__main__":
    main()
