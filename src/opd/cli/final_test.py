"""The final test: read the final month(s) once, with everything frozen (protocol 2.1, 2.6).

    python -m opd.cli.final_test --month 8                        # real data
    python -m opd.cli.final_test --dataset synthetic --month 11 12   # SYNTHETIC data, untouched months

Exit codes: 0 ran; 2 refused because the code, settings or data changed since ``selection_frozen``; 3 refused because
this month was already read (use ``--rerun-reason "<why>"`` to override, which is logged). It scores the deployed
recipe, the pipeline as shipped and the fixed comparators on the same rows, with a confidence interval for every
comparison, and judges the pre-registered success criteria (2.6) as PASS or FAIL whatever they say.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from opd.config import project_root
from opd.evaluation import ledger
from opd.evaluation import significance as sig
from opd.evaluation.backtest import run_backtest
from opd.evaluation.candidates import legacy_factories
from opd.evaluation.datasets import DATASETS, load_dataset
from opd.serving.candidates import OnlineCandidate

COMPARATORS = ("hgb", "rf", "ridge_scaled", "prev_month_wing_mean", "train_median")
MIN_SLICE_ROWS = 30
COVERAGE_BAND = (0.70, 0.90)
WING_FLOOR = 0.60


class FinalTestRefused(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _factories(cfg: dict, deployed: dict) -> dict:
    factories = {n: f for n, f in legacy_factories(cfg).items() if n in COMPARATORS}
    factories["champion"] = lambda: OnlineCandidate(cfg, name="champion", refit=deployed["recipe"] == "refit",
                                                    aci_gamma=float(deployed["gamma"]))
    factories["v2_as_shipped"] = lambda: OnlineCandidate(cfg, name="v2_as_shipped")
    return factories


def _slice_table(rows: pd.DataFrame, column: str, margin: float) -> list[dict]:
    out = []
    for value, group in rows.groupby(column):
        point = sig.point_forecast(group)
        inside = (group["actual"] >= group["p10"]) & (group["actual"] <= group["p90"])
        out.append({column: value, "n": int(len(group)), "mae": float(np.abs(point - group["actual"]).mean()),
                    "coverage": float(inside.mean()),
                    "note": "insufficient evidence (n < 30)" if len(group) < MIN_SLICE_ROWS else ""})
    return out


def run_final_test(cfg: dict, frame: pd.DataFrame, months: list[int], selection: dict, out_dir: Path, *,
                   root: Path, dataset: str = "real", rerun_reason: str = "") -> dict:
    entries = ledger.read(root)
    frozen = [e for e in entries if e["event"] == "selection_frozen"]
    if not frozen:
        raise FinalTestRefused(2, "no selection_frozen entry in the ledger: run opd.cli.select first")
    if ledger.tree_sha256(root) != frozen[-1]["sha256_frozen_tree"]:
        raise FinalTestRefused(2, "code, settings or data changed since selection_frozen; the final test will not run")
    already = [e for e in entries if e["event"] == "final_test_run" and set(months) & set(e["months_read"])
               and e["reason"].startswith(f"{dataset}:")]
    if already and not rerun_reason:
        raise FinalTestRefused(3, f"month(s) {sorted(set(months) & set(already[-1]['months_read']))} were already read "
                                  f"({already[-1]['time_utc']}); pass --rerun-reason to run again (it is logged)")

    ev = cfg["evaluation"]
    deployed = selection["deployed"]
    margin = ev["underestimate_margin_min"]
    report = run_backtest(_factories(cfg, deployed), frame, cfg, first_month=min(months), last_month=max(months),
                          include_legacy=False)
    rows = report.predictions[report.predictions["window"].str[-2:].astype(int).isin(months)]
    dates = rows[rows["candidate"] == "champion"].set_index("record_id")["date"]

    models: dict[str, dict] = {}
    for name in ("champion", "v2_as_shipped", *COMPARATORS):
        group = rows[rows["candidate"] == name].set_index("record_id").loc[dates.index]
        error = np.abs(sig.point_forecast(group) - group["actual"])
        mae = sig.day_block_bootstrap(error.to_numpy(), group["date"].to_numpy(), **sig._settings(cfg))
        entry = {"n": int(len(group)), "mae": mae["mean"], "mae_ci": [mae["ci_low"], mae["ci_high"]],
                 "underestimation_rate": float(((group["actual"] - sig.point_forecast(group)) >= margin).mean())}
        if name in ("champion", "v2_as_shipped"):
            inside = ((group["actual"] >= group["p10"]) & (group["actual"] <= group["p90"])).to_numpy()
            cov = sig.coverage_ci(inside, group["date"].to_numpy(), cfg)
            entry.update({"coverage": cov["coverage"], "coverage_ci": [cov["ci_low"], cov["ci_high"]],
                          "mean_width_min": float((group["p90"] - group["p10"]).mean())})
        models[name] = entry

    pairs = {f"champion_vs_{c}": ("champion", c) for c in COMPARATORS}
    pairs["v2_as_shipped_vs_hgb"] = ("v2_as_shipped", "hgb")
    verdicts = {label: sig.compare_in_report(rows, a, b, cfg, windows=None) for label, (a, b) in pairs.items()}
    sensitivity_run = sig.sensitivity(*_arrays(rows, "champion", "hgb"), cfg)

    champion_rows = rows[rows["candidate"] == "champion"]
    slices = {"wing": _slice_table(champion_rows, "wing", margin), "department": _slice_table(champion_rows, "department", margin)}
    a = verdicts["champion_vs_hgb"]["verdict"] != sig.WORSE
    b = verdicts["champion_vs_prev_month_wing_mean"]["verdict"] == sig.BETTER
    coverage = models["champion"]["coverage"]
    last_select = selection.get("last_select_month_coverage")
    c = COVERAGE_BAND[0] <= coverage <= COVERAGE_BAND[1] and last_select is not None and last_select >= COVERAGE_BAND[0]
    d = not any(s["coverage"] < WING_FLOOR for s in slices["wing"] if s["n"] >= MIN_SLICE_ROWS)
    criteria = {
        "a_not_worse_than_hgb": {"pass": bool(a), "detail": verdicts["champion_vs_hgb"]["verdict"]},
        "b_better_than_previous_month_wing_mean": {"pass": bool(b), "detail": verdicts["champion_vs_prev_month_wing_mean"]["verdict"]},
        "c_coverage_in_band_and_last_select_month_ok": {"pass": bool(c), "detail": f"final {coverage:.3f}, last select month {last_select}"},
        "d_no_wing_below_floor": {"pass": bool(d), "detail": [s for s in slices["wing"] if s["n"] >= MIN_SLICE_ROWS and s["coverage"] < WING_FLOOR]},
    }
    v2_verdict = verdicts["v2_as_shipped_vs_hgb"]["verdict"]
    v2_statement = {sig.WORSE: "v2 FAILS against the old model on the final month.",
                    sig.NO_DIFFERENCE: "v2 is not shown to differ from the old model on the final month: the claim 'v2 beats the old models' is withdrawn.",
                    sig.BETTER: "v2 beats the old model on the final month."}[v2_verdict]
    worst = champion_rows.assign(error=lambda f: sig.point_forecast(f) - f["actual"])
    worst = worst.reindex(worst["error"].abs().sort_values(ascending=False).index).head(10)

    result = {"dataset": dataset, "synthetic": dataset == "synthetic", "months": months, "deployed": deployed, "models": models,
              "verdicts": verdicts, "slices": slices, "sensitivity": sensitivity_run, "criteria": criteria,
              "all_criteria_pass": all(v["pass"] for v in criteria.values()), "v2_statement": v2_statement,
              "worst_errors": worst[["record_id", "date", "wing", "department", "actual", "p50", "error"]].to_dict("records"),
              "limits": ("SYNTHETIC data: tests the method, says nothing about a real hospital." if dataset == "synthetic" else
                         "August was already seen by earlier decisions (previously-seen, single-use final month), not an independent test.")}
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "final_test" if dataset == "real" else f"final_test_{dataset}"
    (out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(markdown(result), encoding="utf-8")
    ledger.append("final_test_run", sha256_of_protocol=frozen[-1]["sha256_of_protocol"],
                  sha256_frozen_tree=frozen[-1]["sha256_frozen_tree"], months_read=sorted(months),
                  reason=f"{dataset}: " + (rerun_reason or "first run"), root=root)
    return result


def _arrays(rows: pd.DataFrame, a: str, b: str):
    ra, rb = (rows[rows["candidate"] == n].set_index("record_id") for n in (a, b))
    common = ra.index.intersection(rb.index)
    ra, rb = ra.loc[common], rb.loc[common]
    return sig.point_forecast(ra).to_numpy(), sig.point_forecast(rb).to_numpy(), ra["actual"].to_numpy(), ra["date"].to_numpy()


def markdown(r: dict) -> str:
    head = "SYNTHETIC data. " if r["synthetic"] else ""
    lines = [f"# Final test ({r['dataset']}), months {r['months']}", "", f"{head}{r['limits']}", "",
             f"Deployed recipe: `{r['deployed']['name']}`. {r['v2_statement']}", "",
             "| Model | n | MAE [95% CI] | Coverage [95% CI] | Width | Told too short |", "|---|---|---|---|---|---|"]
    for name, m in r["models"].items():
        cov = f"{m['coverage']:.1%} [{m['coverage_ci'][0]:.1%}, {m['coverage_ci'][1]:.1%}]" if "coverage" in m else "-"
        lines.append(f"| {name} | {m['n']} | {m['mae']:.2f} [{m['mae_ci'][0]:.2f}, {m['mae_ci'][1]:.2f}] | {cov} | "
                     f"{format(m['mean_width_min'], '.0f') if 'mean_width_min' in m else '-'} | {m['underestimation_rate']:.1%} |")
    lines += ["", "## Comparisons (A vs B: negative delta means A is better)", "",
              "| Comparison | Delta MAE [95% CI] | Relative gain | Verdict |", "|---|---|---|---|"]
    for label, v in r["verdicts"].items():
        lines.append(f"| {label} | {v['delta']:+.2f} [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}] | {v['relative_improvement']:+.1%} | {v['verdict']} |")
    lines += ["", f"Differences smaller than about {r['verdicts']['champion_vs_hgb']['ci_half_width']:.2f} min cannot be detected on this data. "
              f"Block-length sensitivity (champion vs hgb): {json.dumps(r['sensitivity']['runs'])}; robust: {r['sensitivity']['robust']}.", "",
              "## Success criteria (pre-registered, 2.6)", "", "| Criterion | Result | Detail |", "|---|---|---|"]
    for name, c in r["criteria"].items():
        lines.append(f"| {name} | {'PASS' if c['pass'] else 'FAIL'} | {c['detail']} |")
    lines += ["", f"**All criteria pass: {r['all_criteria_pass']}**", ""]
    for column in ("wing", "department"):
        lines += [f"## By {column}", "", f"| {column} | n | MAE | Coverage | Note |", "|---|---|---|---|---|"]
        lines += [f"| {s[column]} | {s['n']} | {s['mae']:.2f} | {s['coverage']:.1%} | {s['note']} |" for s in r["slices"][column]]
        lines.append("")
    lines += ["## Ten largest errors (champion)", "", "| record | date | wing | department | actual | p50 | error |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {w['record_id']} | {w['date']} | {w['wing']} | {w['department']} | {w['actual']:.0f} | {w['p50']:.0f} | {w['error']:+.0f} |"
              for w in r["worst_errors"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=DATASETS, default="real")
    parser.add_argument("--month", type=int, nargs="+", required=True)
    parser.add_argument("--rerun-reason", default="")
    parser.add_argument("--out", default="results/evaluation")
    args = parser.parse_args()
    root = project_root()
    frame, cfg = load_dataset(args.dataset, root)
    stem = "selection" if args.dataset == "real" else f"selection_{args.dataset}"
    selection = json.loads((root / args.out / f"{stem}.json").read_text(encoding="utf-8"))
    try:
        result = run_final_test(cfg, frame, args.month, selection, root / args.out, root=root, dataset=args.dataset,
                                rerun_reason=args.rerun_reason)
    except FinalTestRefused as refusal:
        print(f"REFUSED: {refusal}")
        raise SystemExit(refusal.code) from None
    print((root / args.out / ("final_test.md" if args.dataset == "real" else f"final_test_{args.dataset}.md")).read_text(encoding="utf-8"))
    raise SystemExit(0 if result else 1)


if __name__ == "__main__":
    main()
