"""Full benchmark: every model, the calibrated serving pipeline and the promotion gate.

    python -m opd.cli.benchmark [--out results/benchmarks]

Settings (tuned hyperparameters, calendar features) come from the champion's manifest, so the
benchmark scores exactly what is deployed. Writes ``benchmark.json``, ``benchmark.md``,
``benchmark_windows.csv`` and ``benchmark_predictions.csv``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from opd.cli.backtest import report_to_json
from opd.config import load_config, project_root
from opd.evaluation.backtest import BacktestReport, decision_backtest
from opd.evaluation.candidates import PhysicsBaselineCandidate, legacy_factories
from opd.evaluation.gates import evaluate_promotion
from opd.evaluation.significance import compare_in_report
from opd.models.candidates import GLMCandidate, HybridCandidate, PlainGBMCandidate
from opd.registry.manifest import read_manifest
from opd.serving.candidates import ConformalCandidate, OnlineCandidate

FEEDBACK_DELAY_ROWS = 5
CHAMPION = "hybrid_conformal_online"
LABELS = {
    "baseline_simple": "Queue formula only",
    "baseline_erlang": "Erlang (M/M/c) formula only",
    "rf": "Old: Random Forest",
    "hgb": "Old: HistGradientBoosting",
    "plain_gbm": "Quantile GBM (no baseline)",
    "glm": "Gamma GLM (fallback)",
    "hybrid": "Hybrid (raw range)",
    "hybrid_conformal": "Hybrid + conformal",
    "hybrid_conformal_online": "Hybrid + conformal + online correction",
}


def configure_from_champion(cfg: dict, root: Path) -> dict:
    manifest = read_manifest(root / cfg["serving"]["model_dir"])
    cfg["model"]["hgb"].update(manifest.config["hgb"])
    cfg["features"]["use_calendar"] = manifest.config["use_calendar"]
    return cfg


def build_factories(cfg: dict) -> dict:
    other = "erlang" if cfg["baseline"]["kind"] == "simple" else "simple"
    default = cfg["features"]["default_avg_consult_min"]
    factories = legacy_factories(cfg)
    factories[f"baseline_{other}"] = lambda: PhysicsBaselineCandidate(other, default)
    factories.update({
        "plain_gbm": lambda: PlainGBMCandidate(cfg),
        "glm": lambda: GLMCandidate(cfg),
        "hybrid": lambda: HybridCandidate(cfg),
        "hybrid_conformal": lambda: ConformalCandidate(cfg),
        CHAMPION: lambda: OnlineCandidate(cfg, feedback_delay=FEEDBACK_DELAY_ROWS),
    })
    return factories


def markdown_summary(report: BacktestReport, decision: dict) -> str:
    def cell(value, fmt):
        return fmt.format(value) if value == value and value is not None else "-"

    lines = [
        "# Benchmark (decision windows): rolling backtest, April to July 2026",
        "",
        f"Windows: {', '.join(report.settings['windows'])}. Each month is predicted from earlier "
        "months only. Waits are in minutes. 'Told too short' = predicted 15+ minutes below actual.",
        "",
        "| Model | MAE | Bias | Told too short | MAE Apr-Jun | MAE Jul | New Wing MAE Jul "
        "| 80% range coverage | Mean range width |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, pooled in report.pooled.items():
        periods = report.periods[name]
        lines.append(
            f"| {LABELS.get(name, name)} | {cell(pooled['mae'], '{:.2f}')} | {cell(pooled['bias'], '{:+.2f}')} "
            f"| {cell(pooled['underestimation_rate'], '{:.1%}')} "
            f"| {cell(periods['stable'].get('mae'), '{:.2f}')} | {cell(periods['drift'].get('mae'), '{:.2f}')} "
            f"| {cell(periods['drift'].get('wing_mae', {}).get('New Wing'), '{:.1f}')} "
            f"| {cell(pooled.get('coverage'), '{:.1%}') if 'coverage' in pooled else '-'} "
            f"| {cell(pooled.get('mean_width_min'), '{:.0f} min') if 'mean_width_min' in pooled else '-'} |")
    lines += ["", f"## Promotion gate: {LABELS[CHAMPION]} vs {LABELS[decision['incumbent']]}", "",
              f"**{'PASS' if decision['promote'] else 'FAIL'}**", ""]
    lines += [f"- {reason}" for reason in decision["reasons"]]
    lines += ["", "These are the windows decisions may read. August is reserved for the final test "
              "(`docs/EVALUATION_PROTOCOL.md`). The earlier project's published numbers (Random Forest 9.32, "
              "HGB 6.50 on its own protocol) were reproduced in `results/stage1_baseline.md`."]
    return "\n".join(lines) + "\n"


def run(out_dir: Path) -> dict:
    root = project_root()
    cfg = configure_from_champion(load_config(root), root)
    frame = pd.read_csv(root / cfg["paths"]["work_dir"] / "labelled.csv")
    report = decision_backtest(build_factories(cfg), frame, cfg)     # select months; the final month is not read here

    incumbent = cfg["gates"]["comparator"]                         # fixed in the protocol, not chosen by results
    significance = compare_in_report(report.predictions, CHAMPION, incumbent, cfg)
    decision = evaluate_promotion(report.pooled[CHAMPION], report.pooled[incumbent], cfg,
                                  significance=significance, require_significance=True)
    summary = {**report_to_json(report), "gate": {**decision.as_dict(), "candidate": CHAMPION,
                                                 "incumbent": incumbent, "significance": significance},
               "feedback_delay_rows": FEEDBACK_DELAY_ROWS}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    (out_dir / "benchmark.md").write_text(
        markdown_summary(report, {**decision.as_dict(), "incumbent": incumbent}), encoding="utf-8")
    report.windows.to_csv(out_dir / "benchmark_windows.csv", index=False)
    report.predictions.to_csv(out_dir / "benchmark_predictions.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/benchmarks")
    args = parser.parse_args()
    summary = run(project_root() / args.out)
    print((project_root() / args.out / "benchmark.md").read_text(encoding="utf-8"))
    raise SystemExit(0 if summary["gate"]["promote"] else 1)


if __name__ == "__main__":
    main()
