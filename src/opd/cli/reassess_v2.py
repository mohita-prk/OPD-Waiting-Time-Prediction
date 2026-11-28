"""POST HOC reassessment of the original v2 results with confidence intervals (protocol applied after the fact).

    python -m opd.cli.reassess_v2 [--predictions <benchmark_predictions.csv>] [--out results/evaluation]

Reads the row-level predictions the original v2 benchmark wrote (taken from the snapshot made before any v3 change, so
nothing is retrained and the original numbers cannot drift) and puts a day-block confidence interval and a verdict on
v2's difference to the old Random Forest and HGB, per month and pooled, plus its range coverage with an interval.
Every window here was seen when v2 was built, so this is a re-reading of old evidence, not a test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from opd.config import load_config, project_root
from opd.evaluation import significance as sig

V2, HGB, RF = "hybrid_conformal_online", "hgb", "rf"
LABEL = "POST HOC: protocol applied after the fact; all windows previously seen"


def default_predictions(root: Path) -> Path:
    return root.parent / "OPD_V2_snapshot_before_v3" / "results" / "benchmarks" / "benchmark_predictions.csv"


def _coverage(rows: pd.DataFrame, cfg: dict) -> dict:
    v2 = rows[rows["candidate"] == V2]
    inside = ((v2["actual"] >= v2["p10"]) & (v2["actual"] <= v2["p90"])).to_numpy()
    out = sig.coverage_ci(inside, v2["date"].to_numpy(), cfg)
    out["mean_width_min"] = float((v2["p90"] - v2["p10"]).mean())
    return out


def reassess(predictions: pd.DataFrame, cfg: dict) -> dict:
    months = sorted(w for w in predictions["window"].unique() if w != "legacy_last30")
    mask = predictions["window"].isin(months)
    data = predictions[mask]

    def block(windows: list[str]) -> dict:
        rows = data[data["window"].isin(windows)]
        return {"windows": windows, "vs_hgb": sig.compare_in_report(rows, V2, HGB, cfg),
                "vs_rf": sig.compare_in_report(rows, V2, RF, cfg), "coverage": _coverage(rows, cfg)}

    by_month = {m: block([m]) for m in months}
    pooled = {"pooled_all_months": block(months), "pooled_without_last_month": block(months[:-1])}
    return {"label": LABEL, "candidate": V2, "months": months, "by_month": by_month, **pooled,
            "bootstrap": cfg["evaluation"]["bootstrap"]}


def markdown(r: dict) -> str:
    lines = [f"# v2 reassessment ({r['label']})", "",
             "The original v2 benchmark, re-read with 95% day-block confidence intervals. These windows were all seen "
             "when v2 was built (hyperparameters were tuned on April-June, the structure and gate also used July and "
             "August), so this describes old evidence. It is not a test. Negative delta = v2 better.", "",
             "| Window | v2 MAE | HGB MAE | v2 - HGB [95% CI] | Verdict vs HGB | v2 - RF [95% CI] | Verdict vs RF | v2 coverage [95% CI] | n rows |",
             "|---|---|---|---|---|---|---|---|---|"]
    rows = {**r["by_month"], "ALL MONTHS": r["pooled_all_months"], "WITHOUT LAST MONTH": r["pooled_without_last_month"]}
    for name, b in rows.items():
        h, f, c = b["vs_hgb"], b["vs_rf"], b["coverage"]
        lines.append(f"| {name} | {h['mae_a']:.2f} | {h['mae_b']:.2f} | {h['delta']:+.2f} [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}] | "
                     f"{h['verdict']} | {f['delta']:+.2f} [{f['ci_low']:+.2f}, {f['ci_high']:+.2f}] | {f['verdict']} | "
                     f"{c['coverage']:.1%} [{c['ci_low']:.1%}, {c['ci_high']:.1%}] | {h['n_rows']} |")
    last = r["months"][-1]
    lines += ["", "## Reading", "",
              f"- The pooled result against HGB: {r['pooled_all_months']['vs_hgb']['verdict']} "
              f"(delta {r['pooled_all_months']['vs_hgb']['delta']:+.2f} min); without {last}: "
              f"{r['pooled_without_last_month']['vs_hgb']['verdict']}.",
              f"- {last} alone against HGB: {r['by_month'][last]['vs_hgb']['verdict']} "
              f"(delta {r['by_month'][last]['vs_hgb']['delta']:+.2f} min).",
              "- A single month has about 150 visits over 30 days, so most single-month verdicts are expected to be "
              "NO DETECTABLE DIFFERENCE; the pooled rows carry the weight.", ""]
    return "\n".join(lines) + "\n"


def run(predictions_path: Path, out_dir: Path) -> dict:
    cfg = load_config()
    result = reassess(pd.read_csv(predictions_path), cfg)
    result["source"] = str(predictions_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v2_reassessment.json").write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    (out_dir / "v2_reassessment.md").write_text(markdown(result), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--out", default="results/evaluation")
    args = parser.parse_args()
    root = project_root()
    source = Path(args.predictions) if args.predictions else default_predictions(root)
    if not source.exists():
        raise SystemExit(f"predictions file not found: {source}")
    run(source, root / args.out)
    print((root / args.out / "v2_reassessment.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
