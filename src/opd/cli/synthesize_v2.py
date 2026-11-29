"""SYNTHETIC OPD data, variant 2 (realistic noise SHAPE), and the REAL-wait fit that calibrates it.

    python -m opd.cli.synthesize_v2 fit      [--out results/nhamcs/noise_fit]     # needs the CDC NHAMCS files
    python -m opd.cli.synthesize_v2 generate [--out data/synth_v2] [--report results/synthetic_v2]

``fit`` characterises the REAL waits (NHAMCS 2019, US emergency departments) and writes noise_fit.json, charts and a README
generated from that JSON only. ``generate`` writes the SYNTHETIC clean / raw / fault-log files, report.json, DATASHEET.md and
charts. It never trains or scores a prediction model: the months of this set are reserved for a future pre-registered
experiment, so only fidelity statistics and the cleaning check are computed. Every file and chart says SYNTHETIC or REAL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from opd.cli.prepare import frame_sha256  # noqa: E402
from opd.config import load_config, project_root  # noqa: E402
from opd.data.cleaning import clean  # noqa: E402
from opd.data.schema import TARGET  # noqa: E402
from opd.data.synthetic import check_cleaning, generate_clean, inject_faults, load_synth_config  # noqa: E402
from opd.data.synthetic_v2 import (  # noqa: E402
    FAMILIES,
    HARD_WAIT_MAX,
    fit_report,
    generate_with_parts,
    load_synth_v2_config,
    old_generator_noise,
    shape_mean,
    spliced_cdf,
    standardised_stats,
    suggested_noise_block,
)
from opd.data.validation import validate_frame  # noqa: E402

BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#f47230", "#00b894", "#666666", "#191919"
FAMILY_COLOURS = {"lognormal": BLUE, "gamma": ORANGE, "weibull": "#9b59b6", "loglogistic": "#e84393", "lognormal_gpd": GREEN}
FIT_DIR = Path("results") / "nhamcs" / "noise_fit"


# --------------------------------------------------------------------------- chart helpers (project style)

def _new_figure(title: str, subtitle: str, ncols: int = 1, width: float = 10.5) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(1, ncols, figsize=(width, 5.6), facecolor="#ffffff", squeeze=False)
    fig.subplots_adjust(top=0.83, left=0.08, right=0.97, bottom=0.14, wspace=0.28)
    fig.text(0.04, 0.965, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.04, 0.915, subtitle, fontsize=10, color=GREY, va="top")
    for ax in axes[0]:
        ax.grid(color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=GREY, length=0)
    return fig, axes[0]


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="#ffffff")
    plt.close(fig)


def _label(ax, x: str, y: str) -> None:
    ax.set_xlabel(x, color=GREY, fontsize=10)
    ax.set_ylabel(y, color=GREY, fontsize=10)


def _family_survival(row: dict, x: np.ndarray) -> np.ndarray:
    p = row["parameters"]
    if row["family"] == "lognormal_gpd":
        return 1 - spliced_cdf(x / p[0], *p[1:])
    return FAMILIES[row["family"]].sf(x, *p)


def chart_fit_survival(report: dict, path: Path) -> None:
    curve = report["survival_curve"]
    p_pos = 1 - report["zeros"]["share_exactly_zero"]
    minutes, surv = np.array(curve["minutes"]), np.array(curve["survival"]) / p_pos
    keep = (minutes >= 1) & (surv > 0)
    fig, (ax,) = _new_figure("REAL waits (US EDs, NHAMCS 2019): data against fitted families",
                             "Survival function P(wait > x) of the positive waits, both axes log; the zero waits are a separate point mass")
    grid = np.geomspace(1, 1500, 300)
    for row in report["families"]:
        ax.plot(grid, _family_survival(row, grid), color=FAMILY_COLOURS[row["family"]], linewidth=2, label=row["family"])
    ax.scatter(minutes[keep], surv[keep], s=14, color=INK, zorder=5, label="REAL data")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 1.2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    _label(ax, "Wait (minutes, REAL US ED)", "P(wait > x | wait >= 1 min)")
    _save(fig, path)


def chart_fit_qq(report: dict, path: Path) -> None:
    keys = ["p10", "p50", "p90", "p99", "p99.9"]
    fig, (ax,) = _new_figure("REAL waits (US EDs, NHAMCS 2019): quantile error of each family",
                             "Fitted quantile over empirical quantile minus 1, positive waits (bars cut at +-100%; 0 is a perfect fit)")
    width = 0.8 / len(report["families"])
    for i, row in enumerate(report["families"]):
        errors = [row["qq_relative_error"][k] for k in keys]
        x = np.arange(len(keys)) + i * width
        ax.bar(x, np.clip(errors, -1, 1), width=width * 0.9, color=FAMILY_COLOURS[row["family"]], label=row["family"])
        for xi, e in zip(x, errors, strict=True):
            if abs(e) > 1:
                ax.text(xi, np.sign(e) * 1.02, f"{e:+.1f}", ha="center", va="bottom" if e > 0 else "top", fontsize=7, color=GREY)
    ax.set_xticks(np.arange(len(keys)) + 0.4 - width / 2)
    ax.set_xticklabels(keys)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_ylim(-1.15, 1.15)
    ax.legend(frameon=False, fontsize=9, ncol=3, labelcolor=INK)
    _label(ax, "Quantile", "Relative error of fitted quantile")
    _save(fig, path)


def chart_fit_tail(report: dict, path: Path) -> None:
    t = report["tail_index"]
    fig, (a, b) = _new_figure("REAL waits (US EDs, NHAMCS 2019): how sensitive is the tail index?",
                              "Left: Hill tail index alpha by number of top values k. Right: generalised-Pareto shape xi by threshold quantile",
                              ncols=2, width=11.5)
    ks = sorted(int(k) for k in t["hill_alpha_by_k"])
    a.plot(ks, [t["hill_alpha_by_k"][str(k)] for k in ks], color=BLUE, linewidth=2, marker="o", markeredgecolor="#ffffff")
    a.set_xscale("log")
    _label(a, "k (largest values used)", "Hill alpha (larger = lighter tail)")
    qs = list(t["gpd_xi_by_threshold_quantile"])
    b.plot([float(q[1:]) for q in qs], list(t["gpd_xi_by_threshold_quantile"].values()), color=ORANGE, linewidth=2, marker="o",
           markeredgecolor="#ffffff")
    lo, hi = t["gpd_xi_p95_cluster_bootstrap_ci95"]
    b.errorbar([0.95], [(lo + hi) / 2], yerr=[[(hi - lo) / 2], [(hi - lo) / 2]], color=GREY, capsize=4, label="95% CI at q=0.95 (resampling hospitals)")
    b.axhline(0, color=GREY, linewidth=0.8)
    b.legend(frameon=False, fontsize=9, labelcolor=INK)
    _label(b, "Threshold quantile", "GPD shape xi (0 = exponential tail)")
    _save(fig, path)


def fit_readme(r: dict) -> str:
    """The README of results/nhamcs/noise_fit, built from the JSON report alone."""
    fam = "\n".join(f"| {f['family']} | {f['ks_distance']:.4f} | {f['aic']:,.0f} | " + " | ".join(
        f"{f['qq_relative_error'][k]:+.1%}" for k in ("p10", "p50", "p90", "p99", "p99.9")) + " |" for f in r["families"])
    t, h, z, g, w = r["tail_index"], r["hospital_variance_share"], r["zeros"], r["gaussian_assumption"], r["within_hospital_shape"]
    cal = w["tail_calibrated_to_marginal"]
    cands = "\n".join(f"| {c['tail_q']} | {c['xi']:+.3f} | {c['beta']:.3f} | {c['objective_sum_sq_log_error']:.4f} |" for c in cal["candidates"])
    ranked = sorted(r["families"], key=lambda f: -f["ks_distance"])
    worst = (f"Worst fits by KS distance: {ranked[0]['family']} ({ranked[0]['ks_distance']:.3f}) and {ranked[1]['family']} "
             f"({ranked[1]['ks_distance']:.3f}); the largest p99.9 error among the single families is "
             f"{max(r['families'][:4], key=lambda f: abs(f['qq_relative_error']['p99.9']))['family']}. A family that fits badly is a finding, not a bug.")
    hill = ", ".join(f"k={k}: {v:.2f}" for k, v in t["hill_alpha_by_k"].items())
    gpd = ", ".join(f"q={k[1:]}: {v:+.3f}" for k, v in t["gpd_xi_by_threshold_quantile"].items())
    return f"""# Noise-shape fit to REAL waits (NHAMCS 2019, US emergency departments)

Generated from `noise_fit.json` only (`python -m opd.cli.synthesize_v2 fit`). Everything in this folder describes
REAL waits from {r['n_visits']:,} visits at {r['n_hospitals']} US hospitals. It feeds the SYNTHETIC generator
`src/opd/data/synthetic_v2.py`; it says nothing about outpatient clinics.

**Limit.** {r['limit']}

## The real wait
Median {r['summary']['median']:g} min, mean {r['summary']['mean']:.1f}, SD {r['summary']['sd']:.1f} (CV {r['summary']['cv']:.2f}), skew {r['summary']['skew']:.2f},
p90 {r['summary']['p90']:g}, p99 {r['summary']['p99']:.0f}, max {r['summary']['max']:g}.
Zero waits: {z['share_exactly_zero']:.2%} exactly 0, {z['share_le_1_min']:.2%} at most 1 min, {z['share_le_2_min']:.2%} at most 2 min.
{z['treatment'].capitalize()}. {r['jitter'].capitalize()}.

## Families fitted to the positive waits
Best single family by KS distance: **{r['best_by_ks']}**; best by AIC over all candidates: **{r['best_by_aic']}**.
KS distance is the largest gap between fitted and empirical CDF; the quantile columns are fitted over empirical minus 1.

| Family | KS distance | AIC | p10 | p50 | p90 | p99 | p99.9 |
|---|---|---|---|---|---|---|---|
{fam}

{worst}
Charts: `noise_fit_survival.png`, `noise_fit_qq_error.png`.

## Tail index
Method: {t['method']}. Hill alpha by k: {hill}. GPD xi by threshold quantile: {gpd}.
GPD xi ranges over [{t['gpd_xi_range_over_thresholds'][0]:+.3f}, {t['gpd_xi_range_over_thresholds'][1]:+.3f}] and Hill alpha over
[{t['hill_alpha_range_over_k'][0]:.2f}, {t['hill_alpha_range_over_k'][1]:.2f}]; 95% CI for xi at q=0.95 (resampling hospitals):
[{t['gpd_xi_p95_cluster_bootstrap_ci95'][0]:+.3f}, {t['gpd_xi_p95_cluster_bootstrap_ci95'][1]:+.3f}]. {t['reading'].capitalize()}.
Chart: `noise_fit_tail_index.png`. The tail index is NOT well determined: it depends on the threshold and on the method.

## Hospital share of variance
One-way ANOVA on log1p(wait), all valid waits: ICC {h['log1p_all_valid_waits']['icc']:.3f} (95% CI {h['log1p_all_valid_waits']['ci95_cluster_bootstrap'][0]:.3f} to {h['log1p_all_valid_waits']['ci95_cluster_bootstrap'][1]:.3f}, resampling hospitals).
On log(positive wait): ICC {h['log_positive_waits']['icc']:.3f} (95% CI {h['log_positive_waits']['ci95_cluster_bootstrap'][0]:.3f} to {h['log_positive_waits']['ci95_cluster_bootstrap'][1]:.3f});
between-hospital SD {h['sigma_hospital_log_positive']:.3f} on the log scale.

## Within-hospital shape
Log residual (hospital mean removed): SD {w['log_residual']['sd_log']:.3f}, skew {w['log_residual']['skew_log']:+.3f}, excess kurtosis {w['log_residual']['excess_kurtosis_log']:+.3f}, KS vs normal {w['log_residual']['ks_vs_normal_log']:.4f}.
Fitted directly, the within-hospital tail is xi = {w['spliced_fit_of_ratio']['xi']:+.3f}. Multiplied by an independent hospital effect that overshoots the real marginal,
so the tail used by the generator was calibrated to the marginal quantiles instead (candidates by splice point, best first chosen by error):

| splice quantile | xi | beta | sum sq log error |
|---|---|---|---|
{cands}

Chosen: splice {cal['tail_q']}, xi {cal['xi']:+.3f}, beta {cal['beta']:.3f}, ratio cap {cal['shape_cap']:.1f}. Remaining quantile errors: {', '.join(f"{k} {v:+.1%}" for k, v in cal['quantile_relative_error'].items())}.

## How far is the Gaussian-noise assumption from reality?
Gaussian fitted to the real waits (mean {g['mean']:.1f}, SD {g['sd']:.1f}): KS distance {g['ks_distance']:.3f}; it puts {g['share_fitted_below_zero']:.1%} of waits below zero;
quantile errors {', '.join(f"{k} {v:+.0%}" for k, v in g['qq_relative_error'].items())}.
Real skew {g['real_skew']:.2f} against 0, excess kurtosis {g['real_excess_kurtosis']:.1f} against 0.
Robust z-quantiles (median, MAD) real against Gaussian: {', '.join(f"{k} {g['real_z_quantiles_vs_gaussian'][k]:.1f} vs {g['gaussian_z_quantiles'][k]:.1f}" for k in g['gaussian_z_quantiles'])}.
"""


def run_fit(out_dir: Path) -> dict:
    from opd.data import nhamcs  # imported here: the CDC files are optional

    visits = nhamcs.load_visits()
    report = fit_report(visits[TARGET].to_numpy(float), visits["hospital"].to_numpy())
    report["suggested_noise_block"] = suggested_noise_block(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "noise_fit.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(fit_readme(report), encoding="utf-8")
    chart_fit_survival(report, out_dir / "noise_fit_survival.png")
    chart_fit_qq(report, out_dir / "noise_fit_qq_error.png")
    chart_fit_tail(report, out_dir / "noise_fit_tail_index.png")
    return report


# --------------------------------------------------------------------------- generate

def wait_summary(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "median": float(np.median(x)), "sd": float(np.std(x, ddof=1)),
            "p90": float(np.quantile(x, 0.9)), "p99": float(np.quantile(x, 0.99)), "max": float(np.max(x)),
            "skew": float(stats.skew(x)), "share_above_200": float(np.mean(x > 200))}


def typo_rule_effect(raw: pd.DataFrame, clean_frame: pd.DataFrame, cleaned: pd.DataFrame, log: pd.DataFrame, check: dict) -> dict:
    """What the fixed 200-minute typo rule does to legitimate waits (waits that were never typos)."""
    truth = clean_frame.set_index("record_id")[TARGET]
    out = cleaned.drop_duplicates("record_id").set_index("record_id")[TARGET]
    typos = set(log.loc[log["fault"] == "target_typo", "record_id"])
    good = out.index.difference(sorted(typos))
    error = (out.loc[good] - truth.loc[good]).abs()
    changed = error[error > 1e-9]
    return {"good_waits_changed": int(check["false_positives"]["good_waits_changed_by_typo_rule"]),
            "good_waits_above_200": int(check["false_positives"]["good_waits_above_200"]),
            "share_of_rows_changed": float(len(changed) / len(truth)),
            "abs_error_of_changed_min": {"mean": float(changed.mean()) if len(changed) else 0.0,
                                         "max": float(changed.max()) if len(changed) else 0.0},
            "typos_recovered": int(check["target_typo"]["handled"]), "typos_injected": int(check["target_typo"]["injected"]),
            "rule": "cleaning divides every wait above 200 minutes by 10, assuming it is a typo; legitimate long waits are damaged"}


def _real_block(root: Path) -> dict | None:
    path = root / FIT_DIR / "noise_fit.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def noise_summary(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "median": float(np.median(x)),
            "median_abs": float(np.median(np.abs(x))), "p1": float(np.quantile(x, 0.01)), "p99": float(np.quantile(x, 0.99)),
            "p99.9": float(np.quantile(x, 0.999)), "max": float(np.max(x)), "min": float(np.min(x))}


def fidelity(parts: dict, frame: pd.DataFrame, old_frame: pd.DataFrame, old_noise: np.ndarray, real: dict | None,
             shape_mean_value: float = float("nan")) -> dict:
    """Shape statistics only: new noise against the real shape and against the old Gaussian noise. No model is fitted."""
    w, noise = parts["shape_w"], parts["noise"]
    q = (0.10, 0.50, 0.90, 0.99, 0.999)
    out: dict = {
        "label": "SYNTHETIC noise shape compared with the REAL shape stored in results/nhamcs/noise_fit/noise_fit.json",
        "old_noise_gaussian": standardised_stats(old_noise), "new_noise": standardised_stats(noise),
        "new_dimensionless_shape_w": {**standardised_stats(w), "ratio_quantiles": {f"p{p * 100:g}": float(np.quantile(w, p)) for p in q},
                                      "mean": float(w.mean()), "cv": float(w.std(ddof=1) / w.mean()),
                                      "zero_share": float(np.mean(w == 0))},
        "noise_minutes": {"old": noise_summary(old_noise), "new": noise_summary(noise),
                          "realised_mean_w": float(w.mean()), "population_mean_w": float(shape_mean_value)},
        "wait_old": wait_summary(old_frame[TARGET].to_numpy()), "wait_new": wait_summary(frame[TARGET].to_numpy()),
        "gaussian_reference_z_quantiles": {f"p{p * 100:g}": float(stats.norm.ppf(p)) for p in (0.01, 0.10, 0.50, 0.90, 0.99, 0.999)},
    }
    if real is not None:
        rs = real["ratio_shape"]
        out["real_dimensionless_shape"] = {"ratio_quantiles": rs["quantiles"], "mean": rs["mean"], "cv": rs["cv"],
                                           "zero_share": real["zeros"]["share_exactly_zero"], **real["standardised_real"]}
        out["real_tail_index"] = {"gpd_xi_range": real["tail_index"]["gpd_xi_range_over_thresholds"],
                                  "hill_alpha_range": real["tail_index"]["hill_alpha_range_over_k"]}
        new_q, real_q = out["new_dimensionless_shape_w"]["ratio_quantiles"], rs["quantiles"]
        out["ratio_quantile_error_new_vs_real"] = {k: float(new_q[k] / real_q[k] - 1) for k in real_q}
    return out


def chart_wait_distribution(report: dict, real: dict | None, old_wait: np.ndarray, new_wait: np.ndarray,
                            old_noise: np.ndarray, new_noise: np.ndarray, path: Path) -> None:
    fig, (a, b) = _new_figure("SYNTHETIC waits: old Gaussian noise vs new heavy-tailed noise",
                              "REAL US ED waits (NHAMCS 2019) shown for the shape only; the synthetic waits are 75-140 minutes, the real median is 15",
                              ncols=2, width=12)
    grid = np.geomspace(1, 1500, 200)
    for wait, colour, name in ((old_wait, ORANGE, "SYNTHETIC old (Gaussian noise)"), (new_wait, BLUE, "SYNTHETIC new (skewed noise)")):
        a.plot(grid, [(wait > g).mean() for g in grid], color=colour, linewidth=2, label=name)
    if real is not None:
        curve = real["survival_curve"]
        a.plot(curve["minutes"], curve["survival"], color=GREEN, linewidth=2, label="REAL US ED (NHAMCS 2019)")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylim(1e-4, 1.2)
    a.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    _label(a, "Wait (minutes, log axis)", "P(wait > x)")
    a.set_title("Wait, raw minutes (scales differ)", color=GREY, fontsize=10, loc="left")

    zgrid = np.linspace(0, 60, 241)
    for noise, colour, name in ((old_noise, ORANGE, "SYNTHETIC old"), (new_noise, BLUE, "SYNTHETIC new")):
        z = (noise - np.median(noise)) / (1.4826 * np.median(np.abs(noise - np.median(noise))))
        s = np.array([(z > g).mean() for g in zgrid])
        b.plot(zgrid[s > 0], s[s > 0], color=colour, linewidth=2, label=name)
    if real is not None:
        rz = real["standardised_real"]
        curve = real["survival_curve"]
        zz = (np.array(curve["minutes"]) - rz["median"]) / rz["mad_scaled"]
        s = np.array(curve["survival"])
        b.plot(zz[s > 0], s[s > 0], color=GREEN, linewidth=2, label="REAL US ED")
    b.plot(zgrid[zgrid < 6], stats.norm.sf(zgrid[zgrid < 6]), color=GREY, linewidth=1, linestyle="--", label="Gaussian")
    b.set_yscale("log")
    b.set_ylim(1e-4, 1.0)
    b.set_xlim(0, 60)
    b.legend(frameon=False, fontsize=8, labelcolor=INK)
    _label(b, "(noise - median) / (1.4826 x MAD)", "P(z > x)")
    b.set_title("Noise shape, scale removed (right tail)", color=GREY, fontsize=10, loc="left")
    _save(fig, path)


def chart_noise_shape(old_noise: np.ndarray, new_noise: np.ndarray, path: Path) -> None:
    fig, (ax,) = _new_figure("SYNTHETIC noise added to the wait: old Gaussian vs new skewed",
                             "wait minus signal, minutes; the typical size is matched, the shape is not (x axis cut at +60 minutes)")
    bins = np.arange(-30, 61, 1.0)
    ax.hist(old_noise, bins=bins, density=True, color=ORANGE, alpha=0.75, label="SYNTHETIC old (Gaussian)")
    ax.hist(new_noise, bins=bins, density=True, color=BLUE, alpha=0.65, label="SYNTHETIC new (skewed, random unit effect)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    _label(ax, "Noise (minutes)", "Density")
    _save(fig, path)


def datasheet(report: dict, cfg: dict) -> str:
    n, rc, t, f = report["noise_model"], report["range_check"], report["typo_rule_effect"], report["fidelity"]
    new, old = f["new_noise"], f["old_noise_gaussian"]
    rd = lambda key: (f"{f['real_dimensionless_shape'][key]:.2f}" if "real_dimensionless_shape" in f else "n/a")  # noqa: E731
    faults = "\n".join(f"| {k} | {v['injected']} | {v['handled']} | {v['missed']} |"
                       for k, v in report["cleaning_check"].items() if k != "false_positives")
    return f"""# Datasheet: SYNTHETIC OPD data set, variant 2 (realistic noise shape)

**This data is synthetic.** Generated by `src/opd/data/synthetic_v2.py` from `config/synth_v2.yaml` (seed {cfg['seed']},
start {cfg['start_date']}). It is a second generator beside the registered one (`config/synth.yaml`, seed 20261127), which
is unchanged. No result computed on it says anything about a real hospital.

## What differs, and the assumption behind it
Same features, regimes, columns and fault injector as the first set. Only the noise changed: instead of symmetric
Gaussian noise (SD about 5 minutes), the wait is `signal + k * signal * (W - E[W])` where `W` is a dimensionless
ratio with a zero point mass ({n['zero_share']:.2%}), a log-normal body with a generalised-Pareto tail, and a random effect per
department x wing x month unit (log SD {n['hospital_sigma_log']}, from a real hospital variance share of 0.37).

**ASSUMPTION.** The shape comes from REAL US emergency-department waits (CDC NHAMCS 2019, median 15 minutes). Our waits
are 75-140 minutes with a linear signal. Only the dimensionless shape was borrowed, never the scale, and applying it to
outpatient-like data is an assumption. The set is NOT realistic about outpatient clinics; it only has a more realistic
noise shape under that assumption.

## Scale rule
`k` = {n['scale_k']:.5f} was chosen so that the median absolute noise equals that of the old Gaussian generator
({n['target_median_abs_noise_min']:.3f} minutes, from the SDs in the config). `E[W]` = {n['shape_mean']:.4f} makes the noise mean zero, so the signal
is still the conditional mean (but the median wait sits below it). The noise grows with the signal (heteroscedastic).

## Composition
- {report['rows_clean']:,} rows, {cfg['start_date']} onward for one year, {cfg['rows_per_day']} visits a day; raw copy {report['rows_raw']:,} rows.
- Columns identical to the first set (`source` = "synthetic_v2"); files `synthetic_v2_clean.csv`, `synthetic_v2_raw.csv`, `fault_log.csv`.
- Month roles are kept from the first set but RESERVED for a future pre-registered experiment. No model was trained or
  scored on this data; only fidelity statistics and the cleaning check were computed.

## Waits and the hard range
Waits above {HARD_WAIT_MAX} minutes before clipping: {rc['rows_above_hard_max_before_clip']}; below the lower clip: {rc['rows_below_lower_clip']}.
Choice: {rc['choice']} The clean set validates with `validate_frame`: {rc['validate_frame_issues'] == 0}.

## Fidelity (shape only)
| Statistic | Old Gaussian noise | New noise | REAL US ED waits |
|---|---|---|---|
| skew | {old['skew']:.2f} | {new['skew']:.2f} | {rd('skew')} |
| excess kurtosis | {old['excess_kurtosis']:.2f} | {new['excess_kurtosis']:.2f} | {rd('excess_kurtosis')} |
| GPD tail shape xi (p90 threshold) | {old['gpd_xi_p90']:+.3f} | {new['gpd_xi_p90']:+.3f} | {rd('gpd_xi_p90')} |
| KS distance to a Gaussian | {old['ks_vs_gaussian']:.3f} | {new['ks_vs_gaussian']:.3f} | {rd('ks_vs_gaussian')} |
| noise p99.9 (minutes) | {f['noise_minutes']['old']['p99.9']:.1f} | {f['noise_minutes']['new']['p99.9']:.1f} | not comparable (scale) |

The dimensionless ratio W (before scaling) against the real ratio to the geometric mean, relative quantile error
(new over real minus 1): {', '.join(f"{k} {v:+.1%}" for k, v in f.get('ratio_quantile_error_new_vs_real', {}).items())}.
The pooled noise is a scale mixture because it grows with the signal, so its tail is somewhat lighter than the real shape's.

Full numbers, including quantiles of the shape, are in `report.json`.

## What the project's cleaning does to the longer waits
The fixed typo rule (waits above 200 minutes divided by 10) changed {t['good_waits_changed']} legitimate waits
({t['share_of_rows_changed']:.2%} of rows; {t['good_waits_above_200']} clean waits exceed 200 minutes) with a mean error of
{t['abs_error_of_changed_min']['mean']:.0f} minutes. In the first set this was 9 waits.

| Fault | Injected | Handled correctly | Missed |
|---|---|---|---|
{faults}

## Limits and intended use
- Use it to test how a method copes with right-skewed, heavy-tailed, clustered noise, under the stated assumption.
- Do not quote any number from it as real-world accuracy. Every file, chart and report using it must say "synthetic".
- Regenerating with the same seed reproduces the files (hashes in `report.json`).
"""


def run(out_dir: Path, report_dir: Path, cfg: dict | None = None, old_cfg: dict | None = None) -> dict:
    root = project_root()
    cfg, old_cfg = cfg or load_synth_v2_config(root), old_cfg or load_synth_config(root)
    frame, parts = generate_with_parts(cfg)
    raw, log = inject_faults(frame, cfg)
    cleaned, cleaning_report = clean(raw, load_config(root), labelled=True, batch=True)
    check = check_cleaning(raw, frame, cleaned, log)
    old_frame, old_noise = generate_clean(old_cfg), old_generator_noise(old_cfg)
    real = _real_block(root)

    uncapped, lo, hi = parts["uncapped_wait"], *cfg["wait_clip_min"]
    issues = validate_frame(frame, labelled=True, unique_ids=True)
    report = {
        "synthetic": True, "variant": "v2: realistic noise SHAPE under a stated assumption (not realistic about outpatient clinics)",
        "seed": cfg["seed"], "start_date": cfg["start_date"], "rows_clean": int(len(frame)), "rows_raw": int(len(raw)),
        "clean_sha256": frame_sha256(frame), "raw_sha256": frame_sha256(raw),
        "no_model_trained": True,
        "reserved": "months of this set are reserved for a future pre-registered experiment; only fidelity statistics were computed",
        "assumption": ("NHAMCS waits are US ED waits (median 15 min); only the dimensionless shape was borrowed, never the scale; "
                       "applying it to outpatient-like waits is an ASSUMPTION"),
        "noise_model": {**cfg["noise"], "scale_k": parts["scale_k"], "target_median_abs_noise_min": parts["target_median_abs_noise"],
                        "shape_mean": shape_mean(cfg["noise"]), "n_units": parts["n_units"], "unit": "department x wing x month",
                        "scale_rule": "k makes the median |noise| equal to the old Gaussian generator's, from the SDs in the config"},
        "range_check": {"hard_range_max": HARD_WAIT_MAX, "clip_min_max": [lo, hi],
                        "rows_above_hard_max_before_clip": int((uncapped > HARD_WAIT_MAX).sum()),
                        "rows_below_lower_clip": int((uncapped < lo).sum()), "max_wait_before_clip": float(uncapped.max()),
                        "validate_frame_issues": len(issues),
                        "choice": (f"clipped at the schema's hard maximum of {HARD_WAIT_MAX} minutes and at {lo} minutes below; "
                                   "schema.py is not changed; the number clipped is reported above")},
        "faults_injected": log["fault"].value_counts().to_dict(), "cleaning_report": cleaning_report.as_dict(),
        "cleaning_check": check, "typo_rule_effect": typo_rule_effect(raw, frame, cleaned, log, check),
        "fidelity": fidelity(parts, frame, old_frame, old_noise, real, shape_mean(cfg["noise"])),
        "roles": cfg["roles"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "synthetic_v2_clean.csv", index=False)
    raw.to_csv(out_dir / "synthetic_v2_raw.csv", index=False)
    log.to_csv(out_dir / "fault_log.csv", index=False)
    (report_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    (report_dir / "DATASHEET.md").write_text(datasheet(report, cfg), encoding="utf-8")
    chart_wait_distribution(report, real, old_frame[TARGET].to_numpy(), frame[TARGET].to_numpy(), old_noise, parts["noise"],
                            report_dir / "synthetic_v2_wait_distribution.png")
    chart_noise_shape(old_noise, parts["noise"], report_dir / "synthetic_v2_noise_shape.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", nargs="?", choices=("generate", "fit"), default="generate")
    parser.add_argument("--out", default=None)
    parser.add_argument("--report", default="results/synthetic_v2")
    args = parser.parse_args()
    root = project_root()
    if args.command == "fit":
        report = run_fit(root / (args.out or FIT_DIR))
        print(json.dumps({"best_by_ks": report["best_by_ks"], "best_by_aic": report["best_by_aic"],
                          "noise_block": report["suggested_noise_block"]}, indent=2))
        return
    report = run(root / (args.out or "data/synth_v2"), root / args.report)
    print(json.dumps({k: report[k] for k in ("rows_clean", "rows_raw", "range_check", "typo_rule_effect")}, indent=2))


if __name__ == "__main__":
    main()
