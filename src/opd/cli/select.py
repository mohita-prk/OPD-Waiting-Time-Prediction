"""Selection run: choose the v3 recipe on the SELECT months, apply the gate, and freeze (protocol 2.5).

    python -m opd.cli.select [--dataset real|synthetic] [--out results/evaluation]

Candidates: the comparators plus the online pipeline in two recipes (``v2`` as shipped, ``refit`` after calibration)
each with every adaptive-conformal step size in ``evaluation.aci_gammas``. Rule 2.5, applied by code:

1. per recipe, take the step size with the smallest worst monthly |coverage - 0.80| (ties within 0.01 go to the smaller step);
2. between the recipes, take the lower pooled MAE (a selection, not a claim);
3. the chosen candidate must pass the gate against the fixed comparator (HGB), with a confidence interval;
4. if it fails, the deployed recipe stays ``v2`` as shipped.

Only the guarded decision backtest is used, so the final month is never read. The run ends by writing
``selection.json`` / ``selection.md`` and a ``selection_frozen`` ledger entry holding a hash of the code, settings and
data: the final test refuses to run if any of them has changed since.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from opd.config import project_root
from opd.evaluation import ledger
from opd.evaluation.backtest import BacktestReport, decision_backtest
from opd.evaluation.candidates import legacy_factories
from opd.evaluation.datasets import DATASETS, load_dataset
from opd.evaluation.gates import evaluate_promotion
from opd.evaluation.significance import compare_in_report
from opd.serving.candidates import OnlineCandidate

RECIPES = ("v2", "refit")
SHIPPED = "v2_g0"                       # the pipeline as shipped: no refit, no adaptive step
TIE = 0.01


def name_of(recipe: str, gamma: float) -> str:
    return f"{recipe}_g{gamma:g}"


def build_factories(cfg: dict) -> dict:
    factories = legacy_factories(cfg)
    for recipe in RECIPES:
        for gamma in cfg["evaluation"]["aci_gammas"]:
            factories[name_of(recipe, gamma)] = (
                lambda recipe=recipe, gamma=gamma: OnlineCandidate(
                    cfg, name=name_of(recipe, gamma), refit=recipe == "refit", aci_gamma=float(gamma)))
    return factories


def worst_coverage_gap(windows: pd.DataFrame, name: str, target: float = 0.80) -> float:
    rows = windows[windows["candidate"] == name]
    return float((rows["coverage"] - target).abs().max())


def choose(windows: pd.DataFrame, pooled: dict, gammas: list[float]) -> dict:
    """Rule 2.5 steps 1 and 2. Returns the chosen recipe, step size and the evidence per recipe."""
    per_recipe = {}
    for recipe in RECIPES:
        gaps = {g: worst_coverage_gap(windows, name_of(recipe, g)) for g in gammas}
        best = min(gaps.values())
        gamma = min(g for g, gap in gaps.items() if gap <= best + TIE + 1e-9)   # ties within 0.01 (float-safe) go to the smaller step
        per_recipe[recipe] = {"gamma": float(gamma), "worst_coverage_gap": gaps[gamma], "all_gaps": gaps,
                              "pooled_mae": pooled[name_of(recipe, gamma)]["mae"]}
    recipe = min(RECIPES, key=lambda r: per_recipe[r]["pooled_mae"])
    return {"recipe": recipe, "gamma": per_recipe[recipe]["gamma"], "per_recipe": per_recipe}


def run_selection(cfg: dict, frame: pd.DataFrame) -> dict:
    report: BacktestReport = decision_backtest(build_factories(cfg), frame, cfg)
    gammas = list(cfg["evaluation"]["aci_gammas"])
    choice = choose(report.windows, report.pooled, gammas)
    chosen = name_of(choice["recipe"], choice["gamma"])
    comparator = cfg["gates"]["comparator"]

    significance = compare_in_report(report.predictions, chosen, comparator, cfg)
    decision = evaluate_promotion(report.pooled[chosen], report.pooled[comparator], cfg,
                                  significance=significance, require_significance=True)
    deployed = chosen if decision.promote else SHIPPED
    last_month = report.settings["windows"][-1]

    per_candidate = {}
    for name in report.pooled:
        rows = report.windows[report.windows["candidate"] == name].set_index("window")
        per_candidate[name] = {
            "pooled": {k: report.pooled[name].get(k) for k in ("mae", "bias", "coverage", "mean_width_min", "underestimation_rate")},
            "by_month": {w: {k: (None if pd.isna(rows.loc[w, k]) else float(rows.loc[w, k])) for k in ("mae", "coverage", "mean_width_min") if k in rows}
                         for w in rows.index}}
    return {
        "months": report.settings["windows"], "comparator": comparator, "per_candidate": per_candidate,
        "rule_2_5": choice,
        "worst_coverage_gap": {n: worst_coverage_gap(report.windows, n) for n in report.pooled if "_g" in n},
        "chosen": {"name": chosen, "recipe": choice["recipe"], "gamma": choice["gamma"]},
        "gate": {**decision.as_dict(), "significance": significance},
        "deployed": {"name": deployed, "recipe": deployed.split("_g")[0], "gamma": float(deployed.split("_g")[1])},
        "last_select_month": last_month,
        "last_select_month_coverage": per_candidate[deployed]["by_month"][last_month].get("coverage"),
        "vs_comparator": {n: compare_in_report(report.predictions, n, comparator, cfg) for n in report.pooled if n != comparator},
        "chosen_vs_shipped": compare_in_report(report.predictions, chosen, SHIPPED, cfg),
        "hgb_params": cfg["model"]["hgb"], "use_calendar": cfg["features"]["use_calendar"],
    }


def markdown(selection: dict, dataset: str) -> str:
    tag = "SYNTHETIC data. " if dataset == "synthetic" else ""
    c, g = selection["chosen"], selection["gate"]
    lines = [f"# Selection run ({dataset})", "",
             f"{tag}Decision windows only: {', '.join(selection['months'])}. The final month was not read. "
             "Numbers are selection results, not claims (docs/EVALUATION_PROTOCOL.md).", "",
             "| Candidate | MAE | Coverage | Width | Worst monthly coverage gap | vs HGB: delta MAE [95% CI] | Verdict |", "|---|---|---|---|---|---|---|"]
    for name, info in selection["per_candidate"].items():
        v = selection["vs_comparator"].get(name)
        gap = selection["worst_coverage_gap"].get(name)
        lines.append(f"| {name} | {info['pooled']['mae']:.2f} | "
                     f"{'-' if info['pooled']['coverage'] is None else format(info['pooled']['coverage'], '.1%')} | "
                     f"{'-' if info['pooled']['mean_width_min'] is None else format(info['pooled']['mean_width_min'], '.0f')} | "
                     f"{'-' if gap is None else format(gap, '.3f')} | "
                     + (f"{v['delta']:+.2f} [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}] | {v['verdict']} |" if v else "- | comparator |"))
    s = g["significance"]
    lines += ["", f"**Chosen by rule 2.5:** recipe `{c['recipe']}`, step size {c['gamma']:g} (`{c['name']}`).",
              f"**Gate vs {selection['comparator']}: {'PASS' if g['promote'] else 'FAIL'}.** "
              f"MAE difference {s['delta']:+.2f} min, 95% CI [{s['ci_low']:+.2f}, {s['ci_high']:+.2f}], verdict {s['verdict']}.", ""]
    lines += [f"- {r}" for r in g["reasons"]]
    lines += ["", f"**Deployed recipe:** `{selection['deployed']['name']}`"
              + ("" if g["promote"] else " (the chosen candidate failed the gate, so the pipeline stays as shipped)"), ""]
    return "\n".join(lines) + "\n"


def run(out_dir: Path, dataset: str = "real", root: Path | None = None) -> dict:
    root = root or project_root()
    frame, cfg = load_dataset(dataset, root)
    selection = run_selection(cfg, frame)
    selection["dataset"] = dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "selection" if dataset == "real" else f"selection_{dataset}"
    (out_dir / f"{stem}.json").write_text(json.dumps(selection, indent=2, default=float) + "\n", encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(markdown(selection, dataset), encoding="utf-8")
    protocol = root / "docs" / "EVALUATION_PROTOCOL.md"
    ledger.append("selection_frozen", sha256_of_protocol=ledger.file_sha256(protocol),
                  sha256_frozen_tree=ledger.tree_sha256(root), months_read=[int(m[-2:]) for m in selection["months"]],
                  reason=f"{dataset}: deployed {selection['deployed']['name']}; chosen {selection['chosen']['name']}; "
                         f"gate {'PASS' if selection['gate']['promote'] else 'FAIL'}", root=root)
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=DATASETS, default="real")
    parser.add_argument("--out", default="results/evaluation")
    args = parser.parse_args()
    selection = run(project_root() / args.out, args.dataset)
    print((project_root() / args.out / ("selection.md" if args.dataset == "real" else f"selection_{args.dataset}.md")).read_text(encoding="utf-8"))
    raise SystemExit(0 if selection["gate"]["promote"] else 1)


if __name__ == "__main__":
    main()
