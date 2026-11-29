"""Render results/README.md from the result files. Every number in it comes from a file; none is typed by hand.

    python deploy/build_results_readme.py            # rewrite results/README.md
    python deploy/build_results_readme.py --check    # exit 1 if the committed file differs from a fresh render

tests/e2e/test_docs_claims.py runs the check, so an edited or stale README fails the test suite.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
OUT = R / "README.md"


def load(relative: str) -> dict:
    return json.loads((R / relative).read_text(encoding="utf-8"))


def ci(low: float, high: float, digits: int = 2) -> str:
    return f"[{low:.{digits}f}, {high:.{digits}f}]"


def signed_ci(v: dict) -> str:
    return f"{v['delta']:+.2f} [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}]"


def pct(x: float) -> str:
    return f"{x:.1%}"


def pct_ci(low: float, high: float) -> str:
    return f"[{low:.1%}, {high:.1%}]"


def final_table(ft: dict, labels: dict[str, str]) -> list[str]:
    lines = ["| Model | MAE (min) [95% CI] | 80% range coverage [95% CI] | Mean width (min) | Told 15+ min too short |", "|---|---|---|---|---|"]
    for key, label in labels.items():
        m = ft["models"][key]
        cov = f"{pct(m['coverage'])} {pct_ci(*m['coverage_ci'])}" if "coverage" in m else "no range"
        width = f"{m['mean_width_min']:.0f}" if "mean_width_min" in m else "-"
        lines.append(f"| {label} | {m['mae']:.2f} {ci(*m['mae_ci'])} | {cov} | {width} | {pct(m['underestimation_rate'])} |")
    return lines


def verdict_table(ft: dict, names: dict[str, str]) -> list[str]:
    lines = ["| Comparison (A vs B; negative = A better) | MAE difference [95% CI] | Verdict |", "|---|---|---|"]
    for key, label in names.items():
        v = ft["verdicts"][key]
        lines.append(f"| {label} | {signed_ci(v)} | **{v['verdict']}** |")
    return lines


def criteria_table(ft: dict) -> list[str]:
    names = {"a_not_worse_than_hgb": "(a) not worse than the old HGB",
             "b_better_than_previous_month_wing_mean": "(b) better than the previous-month wing mean",
             "c_coverage_in_band_and_last_select_month_ok": "(c) 80% range coverage between 70% and 90%, and last selection month at least 70%",
             "d_no_wing_below_floor": "(d) no wing with n >= 30 below 60% coverage"}
    lines = ["| Pre-registered criterion | Result |", "|---|---|"]
    lines += [f"| {names[k]} | **{'PASS' if v['pass'] else 'FAIL'}** |" for k, v in ft["criteria"].items()]
    lines.append(f"\nAll criteria pass: **{ft['all_criteria_pass']}**.")
    return lines


def junit_tests() -> tuple[int, int, int]:
    root = ET.parse(R / "tests" / "junit.xml").getroot()
    suite = root if root.tag == "testsuite" else root[0]
    return int(suite.get("tests")), int(suite.get("failures")) + int(suite.get("errors")), int(suite.get("skipped"))


def coverage_total() -> float:
    root = ET.parse(R / "tests" / "coverage.xml").getroot()
    covered = int(root.get("lines-covered")) + int(root.get("branches-covered"))
    valid = int(root.get("lines-valid")) + int(root.get("branches-valid"))
    return covered / valid


def last_line(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1]


V4_SECTION_HEADING = "## V4 evaluation (NHAMCS real data and synth_v2 synthetic)"
V4_FINAL_DATASETS = ("nhamcs2022", "nhamcs2021", "nhamcs2020", "synth_v2")


def load_v4(v4_dir: Path, relative: str) -> dict:
    """Read one V4 result file. A missing file raises FileNotFoundError: there is no placeholder."""
    return json.loads((v4_dir / relative).read_text(encoding="utf-8"))


def decision_sentence(decision: dict) -> str:
    """'B0, no candidate adopted; unchanged by final results', built from the headline_decision block."""
    changed = "CHANGED by final results" if decision["changed_by_final_results"] else "unchanged by final results"
    return f"{decision['candidate']}, {decision['outcome']}; {changed}"


def v4_candidate_table(d: dict) -> list[str]:
    """MAE, verdict vs B0, marginal coverage, worst group, units below the floor and 7.4 for each candidate."""
    kind, tab, met = d["kind"], d["table"], d["metrics"]
    lo_band, hi_band = d["settings"]["endpoints"]["coverage_band"]
    min_n = d["settings"]["endpoints"]["group_min_n"]
    ref = met["B0"]
    floor, unit = ref["units"]["floor"], ref["units"]["unit_label"]
    group = ref["group_label"]
    lines = [f"| Candidate ({kind}) | MAE (min) [95% CI] | Versus B0 (min) [95% CI] (relative change), verdict | "
             f"Coverage [95% CI] (band {lo_band:.2f}-{hi_band:.2f}) | Worst {group} (n of at least {min_n}) | "
             f"{unit.capitalize()}s below {floor:.2f} | 7.4 criteria |", "|---|---|---|---|---|---|---|"]
    for key, t in tab.items():
        mae = t["mae_minutes"]
        mae_cell = f"{mae['mean']:.2f} {ci(mae['ci_low'], mae['ci_high'])}"
        v = t["vs_B0"]
        vs = "reference" if v is None else f"{signed_ci(v)} ({-v['relative_improvement']:+.1%}), **{v['verdict']}**"
        if key == "PHYSICS":                                       # a point estimate only: no interval exists
            lines.append(f"| {t['name']} | {mae_cell} | {vs} | no interval | no interval | no interval | not applicable |")
            continue
        m, w, u, c = t["marginal"], t["worst_group"], t["units"], t["criteria_7_4"]
        lines.append(f"| {t['name']} | {mae_cell} | {vs} | {m['coverage']:.3f} {ci(m['ci_low'], m['ci_high'], 3)}, "
                     f"{'in band' if m['in_band'] else 'OUT of band'} | {w['coverage']:.3f} ({str(w['slice']).replace('|', ', ')}, n = {w['n']}) | "
                     f"{pct(u['share_below_floor'])} | {c['verdict']} |")
    return lines


def v4_long_wait_table(d: dict) -> list[str]:
    """Coverage of the 80% range for visits whose true wait was above 200 minutes, per candidate."""
    rows = []
    for key, t in d["table"].items():
        if key == "PHYSICS":
            continue
        band = [b for b in d["metrics"][key]["by_true_wait_band"] if b["slice"] == "> 200"]
        if len(band) != 1:
            raise KeyError(f"{d['dataset_id']} {key}: no unique '> 200' true-wait band")
        b = band[0]
        note = f"; {b['note']}" if b["note"] else ""
        rows.append(f"| {t['name']} | {b['n']}{note} | {b['coverage']:.3f} |")
    return [f"| Candidate ({d['kind']}) | Visits with a true wait above 200 min | Share inside the 80% range |", "|---|---|---|", *rows]


def v4_offset_table(d: dict) -> list[str]:
    """Secondary per-hospital offset replay: paired MAE change with offsets, per candidate."""
    sec = d["secondary_offset_replay"]
    lines = [f"| Candidate ({d['kind']}) | MAE without offsets | MAE with offsets [95% CI] | Difference [95% CI] (relative), verdict | "
             "Hospitals below floor: without / offsets / offsets + ACI |", "|---|---|---|---|---|"]
    for key, e in sec["table"].items():
        p, mo, hb = e["paired_with_vs_without"], e["mae_with_offsets"], e["share_hospitals_below_floor"]
        lines.append(f"| {d['table'][key]['name']} | {e['mae_without_offsets']['mean']:.2f} | {mo['mean']:.2f} {ci(mo['ci_low'], mo['ci_high'])} | "
                     f"{p['delta']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] ({-p['relative_improvement']:+.1%}), **{p['verdict']}** | "
                     f"{pct(hb['without'])} / {pct(hb['offsets'])} / {pct(hb['offsets_aci'])} |")
    return lines


def v4_exceedance_table(d: dict) -> list[str]:
    """Probability of a wait above 60, 120 and 200 minutes (clamped, as served): AUC and Brier skill."""
    lines = [f"| Threshold ({d['kind']}) | Visits above | Base rate | AUC [95% CI] | Brier skill [95% CI] |", "|---|---|---|---|---|"]
    for e in d["exceedance"]["thresholds"].values():
        a, s = e["auc_clamped"], e["brier_skill_clamped"]
        lines.append(f"| over {e['threshold_minutes']:.0f} min | {e['n_positive']} | {e['base_rate']:.3f} | "
                     f"{a['value']:.3f} {ci(a['ci_low'], a['ci_high'], 3)} | {s['value']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] |")
    return lines


def v4_nonregression_table(nr: dict) -> list[str]:
    lines = [f"| Comparison ({nr['kind']}) | MAE V4 / V3 (difference) | Coverage V4 / V3 (difference) | Under-estimation V4 / V3 |", "|---|---|---|---|"]
    for key, c in nr["comparison_with_v3_record"].items():
        a, b, dif = c["v4"], c["v3_recorded"], c["difference_v4_minus_v3"]
        lines.append(f"| {key.replace('C1_asis', 'C1 as it is').replace('_', ' ')} | {a['mae']:.2f} / {b['mae']:.2f} ({dif['mae']:+.2f}) | "
                     f"{a['coverage']:.3f} / {b['coverage']:.3f} ({dif['coverage']:+.3f}) | "
                     f"{a['underestimation_rate']:.3f} / {b['underestimation_rate']:.3f} |")
    return lines


def v4_section(v4_dir: Path) -> list[str]:
    """The V4 section, generated only from results/v4/**.json. Any missing key or file raises: no placeholder is printed."""
    finals = {name: load_v4(v4_dir, f"final/{name}.json") for name in (*V4_FINAL_DATASETS, "nonregression")}
    dev, shrink = load_v4(v4_dir, "dev/dev_results.json"), load_v4(v4_dir, "shrinkage_r.json")
    sentences = {decision_sentence(d["headline_decision"]) for d in finals.values()}
    if len(sentences) != 1:
        raise ValueError(f"the final files disagree on the headline decision: {sorted(sentences)}")
    L: list[str] = []
    a = L.append
    a(V4_SECTION_HEADING)
    a("")
    a("Generated only from `v4/final/*.json`, `v4/dev/dev_results.json` and `v4/shrinkage_r.json`. Every table below is labelled "
      "**REAL** or **SYNTHETIC**. The banner at the top of this file describes the earlier sections: the **REAL** tables here are US "
      "emergency-department data (CDC NHAMCS), not an Indian outpatient clinic and not any specific hospital. The **SYNTHETIC** tables "
      "come from this project's own generator and say nothing about a real clinic. The two kinds are never pooled.")
    a("")
    a(f"**Pre-registered decision: {sentences.pop()}.** Development outcome: "
      + "; ".join(f"{name} {x['chosen']}, {x['outcome']}" for name, x in dev["decision"].items()) + ". "
      "Nothing can be adopted from the final data; the final tables describe every candidate with the same measures.")
    a("")
    a("Full plain-language summary: [`docs/V4_FINAL_RESULTS.md`](../docs/V4_FINAL_RESULTS.md). Per-dataset result files: "
      + ", ".join(f"[`v4/final/{n}.md`](v4/final/{n}.md)" for n in (*V4_FINAL_DATASETS, "nonregression")) + ".")
    a("")
    a("Verdict versus B0 (median by group): BETTER only if the whole 95% interval is below zero and the error is at least 5% lower; "
      "WORSE if the whole interval is above zero; otherwise NO DETECTABLE DIFFERENCE. Negative differences favour the candidate. "
      "Section 7.4 is MET only if all three calibration criteria pass.")
    a("")
    for name in V4_FINAL_DATASETS:
        d = finals[name]
        title = {"nhamcs2022": "NHAMCS 2022, PRIMARY", "nhamcs2021": "NHAMCS 2021, SECONDARY",
                 "nhamcs2020": "NHAMCS 2020, STRESS TEST (COVID year, reported separately)",
                 "synth_v2": "synth_v2 months 11-12"}[name]
        a(f"### {title}")
        a("")
        a(f"**{d['kind']}.** {d['label']}. Role: {d['role']}. {d['table']['B0']['mae_minutes']['n_rows']} rows, "
          f"{d['metrics']['B0']['units']['n_hospitals']} {d['metrics']['B0']['units']['unit_label']}s. Source: `v4/final/{name}.json`.")
        a("")
        L += v4_candidate_table(d)
        a("")
        a(f"**{d['kind']}.** Coverage by true wait: share of visits whose actual wait was above 200 minutes that fell inside the 80% range.")
        a("")
        L += v4_long_wait_table(d)
        a("")
        if "secondary_offset_replay" in d:
            sec = d["secondary_offset_replay"]
            a(f"**{d['kind']}.** {sec['label']}: per-hospital offset replay (needs outcome feedback from the same hospital; frozen r = {sec['r']:.4f}, "
              f"estimated on {shrink['year']} development data only). Negative difference = offsets reduced the error.")
            a("")
            L += v4_offset_table(d)
            a("")
            a(f"**{d['kind']}.** Probability of a long wait (exceedance), clamped probabilities as served. Brier skill above zero beats always guessing the base rate.")
            a("")
            L += v4_exceedance_table(d)
            a("")
        else:
            a(f"No offset replay or exceedance table exists for {name}; the file has none ({d['settings']['design']['scheme']} calibration, static).")
            a("")
    nr = finals["nonregression"]
    a("### Non-regression on the old synthetic set")
    a("")
    a(f"**{nr['kind']}.** {nr['label']}. {nr['statement'][0].upper() + nr['statement'][1:]}. Source: `v4/final/nonregression.json`.")
    a("")
    L += v4_nonregression_table(nr)
    a("")
    return L


def render() -> str:
    ft, fs = load("evaluation/final_test.json"), load("evaluation/final_test_synthetic.json")
    sel, rea = load("evaluation/selection.json"), load("evaluation/v2_reassessment.json")
    sel_s = load("evaluation/selection_synthetic.json")
    lat = load("benchmarks/latency_ab.json")
    tests, test_problems, test_skipped = junit_tests()
    def labels_for(data: dict) -> dict[str, str]:
        return {"champion": f"Chosen model (`{data['deployed']['name']}`)", "v2_as_shipped": "v2 as originally shipped",
                "hgb": "Old HistGradientBoosting", "rf": "Old Random Forest", "ridge_scaled": "Scaled Ridge",
                "prev_month_wing_mean": "Previous-month wing mean (naive)", "train_median": "Training median (naive)"}
    labels, labels_s = labels_for(ft), labels_for(fs)
    names = {"champion_vs_hgb": "Chosen model vs old HGB", "champion_vs_rf": "Chosen model vs old Random Forest",
             "champion_vs_ridge_scaled": "Chosen model vs scaled Ridge",
             "champion_vs_prev_month_wing_mean": "Chosen model vs previous-month wing mean",
             "champion_vs_train_median": "Chosen model vs training median",
             "v2_as_shipped_vs_hgb": "v2 as originally shipped vs old HGB"}
    champ, hgb = ft["models"]["champion"], ft["models"]["hgb"]
    schamp, shgb = fs["models"]["champion"], fs["models"]["hgb"]

    L: list[str] = []
    a = L.append
    a("# OPD Pulse: results")
    a("")
    a("> **Synthetic data.** The data behind every number here is synthetic. Nothing in this folder says anything about a real hospital. "
      "This file is generated by `deploy/build_results_readme.py` from the result files; a test fails if it is edited by hand.")
    a("")
    a("## Honesty statement (from the pre-registered protocol, `docs/EVALUATION_PROTOCOL.md`)")
    a("")
    a(f"> {ft['limits']}")
    a("")
    a("The evaluation rules were written and hashed before any modelling change, every comparison carries a 95% confidence interval "
      "(day-block bootstrap), and each final month was read once. `evaluation/ledger.json` records every step.")
    a("")
    a("## What the final tests found")
    a("")
    v = ft["verdicts"]["champion_vs_hgb"]
    a(f"1. **Real data, final month (August, {champ['n']} visits).** The chosen model's error is {champ['mae']:.2f} minutes {ci(*champ['mae_ci'])}; "
      f"the old HGB's is {hgb['mae']:.2f} {ci(*hgb['mae_ci'])}. The difference is {signed_ci(v)}: **{v['verdict']}**. "
      f"The original v2 as shipped was **{ft['verdicts']['v2_as_shipped_vs_hgb']['verdict']}** than HGB on this month. By the pre-registered rule: {ft['v2_statement']}")
    a(f"2. **Untouched generated months (11 and 12, {schamp['n']} visits, synthetic).** The chosen model scored {schamp['mae']:.2f} {ci(*schamp['mae_ci'])} "
      f"against {shgb['mae']:.2f} for the old HGB and {fs['models']['ridge_scaled']['mae']:.2f} for a plain scaled Ridge. "
      f"Versus HGB: **{fs['verdicts']['champion_vs_hgb']['verdict']}**; versus Ridge: **{fs['verdicts']['champion_vs_ridge_scaled']['verdict']}**. "
      f"All pre-registered criteria pass: **{fs['all_criteria_pass']}**.")
    a(f"3. **The range is what works.** On the real final month the 80% range covered {pct(champ['coverage'])} of real waits "
      f"{pct_ci(*champ['coverage_ci'])} with the adaptive step, against {pct(ft['models']['v2_as_shipped']['coverage'])} for v2 as shipped (too wide).")
    a("")
    a("## 1. Real final month (August)")
    a("")
    a(f"Previously seen by earlier decisions, so a single-use final month, **not an independent test**. n = {champ['n']} visits.")
    a("")
    L += final_table(ft, labels)
    a("")
    L += verdict_table(ft, names)
    a("")
    a(f"Differences smaller than about {ft['verdicts']['champion_vs_hgb']['ci_half_width']:.2f} minutes cannot be detected on this data. "
      f"The verdict against HGB is {'the same' if ft['sensitivity']['robust'] else 'NOT the same'} at block lengths 1, 3 and 7.")
    a("")
    L += criteria_table(ft)
    a("")
    new_wing = next(s for s in ft["slices"]["wing"] if s["wing"] == "New Wing")
    a(f"Slice caution: the New Wing has n = {new_wing['n']}, below the 30-row minimum for a verdict, and {pct(new_wing['coverage'])} coverage. Criterion (d) passes only because "
      "slices under 30 rows are exempt; treat the New Wing coverage as a weakness.")
    a("")
    a("## 2. Untouched generated months (synthetic)")
    a("")
    a(f"Months 11 and 12 of the generated set (`config/synth.yaml`), read once after everything was frozen. They contain a regime no real month shows. "
      f"Deployed recipe on this set: `{fs['deployed']['name']}`. n = {schamp['n']}.")
    a("")
    L += final_table(fs, labels_s)
    a("")
    L += verdict_table(fs, names)
    a("")
    L += criteria_table(fs)
    a("")
    a("The probable cause is a hypothesis that was **not tested**: the boosted residual model learned surge-specific patterns from months 7 and 8 "
      "that do not hold later, and the online correction is per wing, so a department-level shift is not corrected.")
    a("")
    a("## 3. Selection months (decisions were made here; not claims)")
    a("")
    a(f"Real data, test windows {', '.join(sel['months'])}. Rule 2.5 chose `{sel['chosen']['name']}`; deployed `{sel['deployed']['name']}`.")
    a("")
    a("| Candidate | MAE (min) | 80% coverage | vs old HGB: MAE difference [95% CI] | Verdict |")
    a("|---|---|---|---|---|")
    for name, info in sel["per_candidate"].items():
        vv = sel["vs_comparator"].get(name)
        cov = pct(info["pooled"]["coverage"]) if info["pooled"]["coverage"] is not None else "-"
        a(f"| {name} | {info['pooled']['mae']:.2f} | {cov} | " + (f"{signed_ci(vv)} | {vv['verdict']} |" if vv else "- | comparator |"))
    a("")
    a(f"On the generated set the selection chose `{sel_s['chosen']['name']}`; refitting helped there and not on the real months, so it is not a reliable gain.")
    a("")
    a("## 4. The original v2 result, re-read with confidence intervals (post hoc)")
    a("")
    a(f"{rea['label']}. Original predictions, all windows previously seen. Negative = v2 better.")
    a("")
    a("| Window | v2 MAE | HGB MAE | v2 minus HGB [95% CI] | Verdict | v2 80% coverage [95% CI] |")
    a("|---|---|---|---|---|---|")
    rows = {**rea["by_month"], "all months": rea["pooled_all_months"], "without the last month": rea["pooled_without_last_month"]}
    for name, b in rows.items():
        h, c = b["vs_hgb"], b["coverage"]
        a(f"| {name} | {h['mae_a']:.2f} | {h['mae_b']:.2f} | {signed_ci(h)} | {h['verdict']} | {pct(c['coverage'])} {pct_ci(c['ci_low'], c['ci_high'])} |")
    a("")
    a("The old pooled advantage is statistically supported but comes from July, the first surge month; on August alone it is not detectable.")
    a("")
    L += v4_section(R / "v4")
    a("## 5. Engineering evidence")
    a("")
    a("| Item | Result | Source |")
    a("|---|---|---|")
    a(f"| Automated tests | {tests} run, {test_problems} failed or errored, {test_skipped} skipped | `tests/junit.xml` |")
    a(f"| Code coverage (lines and branches together) | {pct(coverage_total())} | `tests/coverage.xml` |")
    scan_code = last_line(R / "security" / "trivy_api.txt").rsplit(":", 1)[-1].strip()
    scan = ("Trivy 0.76.2, fixable HIGH and CRITICAL findings: none (exit code 0)" if scan_code == "0"
            else f"Trivy 0.76.2 reported fixable HIGH or CRITICAL findings (exit code {scan_code})")
    a(f"| Image vulnerability scan | {scan} | `security/trivy_api.txt`, `logs/ci_local.txt` |")
    a(f"| Software bill of materials | {len(json.loads((R / 'security' / 'sbom_api.json').read_text(encoding='utf-8'))['components'])} components | `security/sbom_api.json` |")
    a("| Kubernetes failure experiments | see the generated table | `k8s/README.md` |")
    a("")
    a("### Latency, original v2 code against current v3 code, same machine, interleaved")
    a("")
    a(f"{lat['v2']['runs']} runs each, median (min-max). A busy desktop: compare the columns, not absolute figures. "
      "The run-to-run spread is larger than any difference between the two versions, so **no performance change is detectable**.")
    a("")
    a("| Measure | v2 | v3 |")
    a("|---|---|---|")
    labels_lat = {"startup_to_ready_seconds": ("Startup to ready (s)", "{:.1f}"), "sequential_p50_ms": ("One client, median (ms)", "{:.0f}"),
                  "sequential_p95_ms": ("One client, p95 (ms)", "{:.0f}"), "concurrent_p50_ms": ("8 clients, median (ms)", "{:.0f}"),
                  "throughput_rps": ("8 clients, requests per second", "{:.1f}"), "memory_mb": ("Server memory (MB)", "{:.0f}")}
    for key, (label, fmt) in labels_lat.items():
        cells = [f"{fmt.format(lat[x][key]['median'])} ({fmt.format(lat[x][key]['min'])}-{fmt.format(lat[x][key]['max'])})" for x in ("v2", "v3")]
        a(f"| {label} | {cells[0]} | {cells[1]} |")
    cont = R / "benchmarks" / "latency_container.json"
    if cont.exists():
        c = json.loads(cont.read_text(encoding="utf-8"))
        a("")
        a("### Latency in the container (Docker Compose, Postgres), median of runs")
        a("")
        a("| Case | One client, median (ms) | 8 clients, median (ms) | Requests per second | Failed |")
        a("|---|---|---|---|---|")
        for case, label in (("database_up", "Database running"), ("database_down", "Database stopped (degraded mode)")):
            if case in c:
                x = c[case]
                a(f"| {label} | {x['sequential_p50_ms']['median']:.0f} | {x['concurrent_p50_ms']['median']:.0f} | "
                  f"{x['throughput_rps']['median']:.1f} | {x['errors']} |")
        if "memory" in c:
            a("")
            measured = "; ".join(x for x in c["memory"].split("; ") if x.startswith("opd_v2-"))
            a(f"Container memory (`docker stats`, the two compose containers): {measured}")
    a("")
    a("## 6. What is in this folder")
    a("")
    a("| Path | Contents |")
    a("|---|---|")
    contents = [("evaluation/", "pre-registered protocol outputs: ledger, selection, final tests, v2 reassessment"),
                ("eda/", "data profile: audit, imputation footprints, shift, leakage table, 3 charts"),
                ("v4/", "V4 evaluation: development and final result files (JSON and markdown), calibration, offset-replay and exceedance checks"),
                ("synthetic/", "generator report, datasheet, fidelity checks, chart (all synthetic)"),
                ("benchmarks/", "benchmark, latency, training report, predictions"),
                ("k8s/", "cluster experiments (generated README + JSON)"),
                ("security/", "image scan and SBOM"),
                ("tests/", "junit and coverage reports"),
                ("logs/", "DVC, CI and test run logs"),
                ("screenshots/", "UI screenshots (`v2/` holds the earlier ones)"),
                ("monitoring/", "drift report and retraining decision"),
                ("charts/", "benchmark charts")]
    for folder, text in contents:
        if (R / folder.rstrip("/")).exists():
            newest = max((p.stat().st_mtime for p in (R / folder.rstrip("/")).rglob("*") if p.is_file()), default=0)
            a(f"| `{folder}` | {text} (newest file {datetime.fromtimestamp(newest):%Y-%m-%d}) |")
    a("")
    a("## 7. Not done, and limits")
    a("")
    for text in [
        "**BLOCKED-ON-USER:** cloud deployment, a DagsHub remote and hosted MLflow, repository secrets and the first GitHub Actions run, the per-person delivery packages, any real raw data (`train.csv` and `later.csv` were never in the repository), and September labels (the only way to get a truly independent real test).",
        "**No independent real test exists.** Every labelled month had influenced a decision; August is a single-use, previously seen final month.",
        "**The synthetic months are assumptions.** Months 9 to 12 of the generated set are invented regimes; results on them test the method, not a hospital.",
        "**Single-node Kubernetes only;** the database uses a local volume; log records buffered during an outage live on the pod's own scratch volume and are lost if that pod is deleted before the database returns.",
        "**Coverage is measured on in-process tests.** The command-line pipelines (`train`, `benchmark`, `simulate`, ...) run under DVC and are not in the coverage figure.",
        "**Fairness is not assessed:** the data has no personal attributes, and no fairness claim is made.",
    ]:
        a(f"- {text}")
    a("")
    a("## Regenerate")
    a("")
    a("```powershell")
    a("python -m pip install --require-hashes -r requirements/ci.lock ; python -m pip install --no-deps -e .")
    a("dvc repro                                   # prepare, eda, synthesize, backtests, train, benchmark, drift")
    a("python -m opd.cli.select ; python -m opd.cli.final_test --month 8   # ledger-guarded: a second final run is refused")
    a("deploy\\ci_local.ps1                         # lint, tests + coverage + Postgres, audit, build, scan")
    a("python deploy/build_results_readme.py       # this file")
    a("```")
    a("")
    return "\n".join(L)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        # the 'newest file' dates change whenever any result is regenerated: compare without them
        strip = lambda t: "\n".join(line.split(" (newest file")[0] for line in t.splitlines())  # noqa: E731
        raise SystemExit(0 if strip(current) == strip(text) else 1)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
