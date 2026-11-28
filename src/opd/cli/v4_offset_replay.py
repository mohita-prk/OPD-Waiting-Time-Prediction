"""V4 within-hospital replay with the S4 unit offsets (Amendment V4-1 (iii)): a SECONDARY analysis on REAL development data.

    python -m opd.cli.v4_offset_replay                  # writes results/v4/offset_replay.json, offset_replay.md, shrinkage_r.json
    python -m opd.cli.v4_offset_replay --stage readme   # re-renders offset_replay.md from the JSON only

DEVELOPMENT DATA ONLY: CDC NHAMCS 2019 (US emergency departments) through ``opd.data.nhamcs.load_visits()``. Any other year is
refused (exit 2) before a file is opened. This is NOT an Indian outpatient clinic and not any specific hospital. It is the
pre-specified secondary analysis of Amendment V4-1 (iii), NOT the section 7.4 measure (that stays the static, cold-start
grouped CV). It assumes the visits of one hospital are exchangeable in time (NHAMCS has no day-of-month), and its per-hospital
state models ONE DEPLOYMENT PER SITE (serving keys carry no unit in the calibration state).

Design, all values from ``config/v4/*.yaml`` (nothing tuned here):

- the outer 5-fold hospital ``GroupKFold`` and the hospital-grouped cross-conformal inputs of ``v4_calibration_check``
  (``fit_cross_conformal_fold``: inner 5-fold over ALL training hospitals, out-of-fold raw quantiles are the calibration
  scores, the model for the test fold is refit on all training hospitals) are imported, not copied;
- per outer fold, r = tau^2/sigma^2 is estimated ONLY from the TRAINING hospitals' out-of-fold log residuals
  (``shrinkage.estimate_r``); the test hospitals' residuals are never used for r;
- each test hospital's visits are replayed in a fixed seeded order (seed 20261128) with the hospital's state starting
  EMPTY (a cold start): offset k_u m_u (EWMA of the unit's log residuals against the PRE-offset median, k = n r/(n r + 1))
  -> Mondrian log margin by triage (cross-conformal scores, min_group_n 100) -> bounded ACI;
- arms: (i) cross-conformal Mondrian, no offsets (static; V2 arm (d) Mondrian); (ii) the same with offsets (static margins,
  offsets updated online); (iii) offsets + ACI replay (serving window, the offset-adjusted score joins the window).

Also writes ``results/v4/shrinkage_r.json``: r estimated on ALL development hospitals' out-of-fold residuals (the outer
out-of-fold predictions: every hospital's residuals come from a model that never saw that hospital), the value frozen for S5
and S7. The ``shrinkage_r_frozen`` ledger event is appended ONLY at the end of a successful run.

Exit codes: 0 ran; 2 refused (a year other than 2019); 4 the CDC 2019 files are not on this machine; 5 would overwrite an
existing output or r is already frozen; 6 Amendment V4-1 is not in the ledger.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from opd.calibration.mondrian import POOLED_GROUP, MondrianCQR, bounded_aci_update
from opd.calibration.shrinkage import (
    apply_offset_minutes,
    ewma_update,
    log_residual,
    unit_offset,
    variance_components,
)
from opd.cli import nhamcs_native as nn
from opd.cli import v4_calibration_check as cc
from opd.config import project_root
from opd.data import nhamcs
from opd.evaluation import ledger

TARGET, YEAR, Refused = cc.TARGET, cc.YEAR, cc.Refused
LABEL = ("REAL DATA: US emergency departments, CDC NHAMCS 2019, development data (not an Indian outpatient clinic, "
         "not any specific hospital)")
CI_LABEL = cc.CI_LABEL
DATA_STATEMENT = ("r = tau^2/sigma^2 was estimated on NHAMCS 2019 development data only (out-of-fold log residuals of all 195 "
                  "development hospitals); no 2020-2022 data and no synth_v2 data were read")
ARMS = ("i_static_no_offsets", "ii_static_with_offsets", "iii_offsets_with_aci")
ARM_NAMES = {"i_static_no_offsets": "(i) Mondrian by triage, cross-conformal, no offsets (static)",
             "ii_static_with_offsets": "(ii) the same with unit offsets (static margins, offsets updated online)",
             "iii_offsets_with_aci": "(iii) offsets + bounded ACI replay (serving window)"}
ARM_SHORT = {"i_static_no_offsets": "(i) no offsets", "ii_static_with_offsets": "(ii) offsets",
             "iii_offsets_with_aci": "(iii) offsets + ACI"}
PRIOR_BINS = ((0, 0, "0"), (1, 4, "1-4"), (5, 19, "5-19"), (20, None, "20+"))     # prior visits seen at the hospital
R_FILE, REPLAY_FILE, README_FILE = "shrinkage_r.json", "offset_replay.json", "offset_replay.md"


# ------------------------------------------------------------------------------------------------------------ guards
def require_development_year(year: int) -> int:
    """Only NHAMCS 2019 is development data. Called before any file is opened."""
    return cc.require_development_year(year)


def load_settings(root: Path | None = None) -> dict:
    """``v4_calibration_check``'s settings plus the two constants this analysis adds from ``config/v4/*.yaml``."""
    root = root or project_root()
    settings = cc.load_settings(root)
    serving, evaluation = cc._yaml(root, "config/v4/serving.yaml"), cc._yaml(root, "config/v4/evaluation.yaml")
    settings["serving"] = {"bias_lambda": serving["bias_lambda"]}
    settings["verdict"] = evaluation["verdict"]
    settings["sources"].update({rel: cc.sha256_file(root / rel) for rel in
                                ("config/v4/serving.yaml", "src/opd/calibration/shrinkage.py", "src/opd/cli/v4_offset_replay.py")})
    return settings


# ------------------------------------------------------------------------------------------------------ r and offsets
def fold_r(ccraw: dict, train: pd.DataFrame) -> dict:
    """r from the TRAINING hospitals' out-of-fold log residuals of one outer fold (never the test hospitals')."""
    residuals = log_residual(ccraw["cal_y"], ccraw["cal"][:, 1])
    return variance_components(train["hospital"].astype("int64").to_numpy(), residuals)


def offset_path(residuals: np.ndarray, r: float, lam: float) -> np.ndarray:
    """The offset used for each visit of ONE unit, in replay order: the state starts empty (offset exactly 0), and the visit's
    own residual joins the EWMA only after it (its outcome is not known when the range is shown)."""
    out, value, n = np.zeros(len(residuals)), 0.0, 0
    for j, residual in enumerate(residuals):
        out[j] = unit_offset(value, n, r)
        value = ewma_update(value, n, float(residual), lam)
        n += 1
    return out


# --------------------------------------------------------------------------------------------------------- the replay
def replay_fold(ccraw: dict, test: pd.DataFrame, r: float, settings: dict, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Replay the visits of every test hospital of one fold, in a fixed seeded order, for the three arms.

    Returns arrays aligned with ``test``: lo/hi/median of each arm, the offset used, the number of prior visits seen at the
    hospital, and for arm (iii) the bound hits, the last alpha_t and whether the group path was used.
    """
    cal_cfg, lam = settings["calibration"], settings["serving"]["bias_lambda"]
    alpha, gamma = cal_cfg["alpha"], cal_cfg["aci"]["gamma"]
    lo_b, hi_b = cal_cfg["aci"]["alpha_t_min"], cal_cfg["aci"]["alpha_t_max"]
    window, g_offset, min_n = cal_cfg["conformal_window"], cal_cfg["log_transform"]["offset"], cal_cfg["mondrian"]["min_group_n"]
    c_lo, c_hi, c_y, c_g = ccraw["cal"][:, 0], ccraw["cal"][:, 2], ccraw["cal_y"], ccraw["cal_group"]
    static = MondrianCQR(alpha, 10 ** 9, g_offset, min_n).fit(c_lo, c_hi, c_y, c_g)          # arms (i) and (ii)
    shuffled = rng.permutation(len(c_y))
    base_window = MondrianCQR(alpha, window, g_offset, min_n).fit(c_lo[shuffled], c_hi[shuffled], c_y[shuffled], c_g[shuffled])
    quant, y, groups = ccraw["test"], test[TARGET].to_numpy(float), cc.triage_keys(test)
    hospitals = test["hospital"].astype("int64").to_numpy()
    n = len(test)
    i_lo, i_hi, _ = static.interval(quant[:, 0], quant[:, 2], groups)
    out = {"i_lo": i_lo, "i_hi": i_hi, "i_med": quant[:, 1].copy(), "offset": np.zeros(n), "prior": np.zeros(n, dtype=int),
           "ii_lo": np.zeros(n), "ii_hi": np.zeros(n), "iii_lo": np.zeros(n), "iii_hi": np.zeros(n), "med_offset": np.zeros(n),
           "iii_hit": np.zeros(n, bool), "iii_alpha": np.zeros(n), "iii_group_path": np.zeros(n, bool)}
    for hospital in np.sort(np.unique(hospitals)):
        visits = rng.permutation(np.flatnonzero(hospitals == hospital))                  # the fixed seeded order
        offsets = offset_path(log_residual(y[visits], quant[visits, 1]), r, lam)          # needs only the pre-offset median
        adjusted = apply_offset_minutes(quant[visits], offsets[:, None])                  # offset first (all three quantiles)
        out["offset"][visits], out["prior"][visits] = offsets, np.arange(len(visits))
        out["med_offset"][visits] = adjusted[:, 1]
        out["ii_lo"][visits], out["ii_hi"][visits], _ = static.interval(adjusted[:, 0], adjusted[:, 2], groups[visits])
        mon = copy.deepcopy(base_window)
        levels = {POOLED_GROUP: alpha}
        for j, i in enumerate(visits):
            lo, hi, g = float(adjusted[j, 0]), float(adjusted[j, 2]), groups[i]
            low_a, high_a, paths = mon.interval(np.array([lo]), np.array([hi]), g, alpha_groups=levels,
                                                alpha_pooled=levels[POOLED_GROUP])
            low, high, level = float(low_a[0]), float(high_a[0]), (g if paths[0] == "group" else POOLED_GROUP)
            miss = not (low <= y[i] <= high)
            levels[level], hit = bounded_aci_update(levels.get(level, alpha), alpha, gamma, miss, alpha_t_min=lo_b, alpha_t_max=hi_b)
            out["iii_lo"][i], out["iii_hi"][i], out["iii_hit"][i] = low, high, hit
            out["iii_alpha"][i], out["iii_group_path"][i] = levels[level], paths[0] == "group"
            mon.update(lo, hi, y[i], g)                      # the score of the OFFSET-ADJUSTED quantiles joins the window
    return out


# ------------------------------------------------------------------------------------------------------------ metrics
def prior_visit_table(inside: np.ndarray, width: np.ndarray, prior: np.ndarray, offset: np.ndarray | None) -> list[dict]:
    rows = []
    for low, high, label in PRIOR_BINS:
        mask = (prior >= low) & ((prior <= high) if high is not None else True)
        row = {"bin": label, "n": int(mask.sum()), "coverage": float(inside[mask].mean()) if mask.any() else None,
               "mean_width": float(width[mask].mean()) if mask.any() else None}
        if offset is not None:
            row["mean_abs_log_offset"] = float(np.abs(offset[mask]).mean()) if mask.any() else None
        rows.append(row)
    return rows


def offset_summary(offset: np.ndarray) -> dict:
    a = np.abs(offset)
    q = np.quantile(a, [0.5, 0.9, 0.99, 1.0])
    return {"mean_abs_log_offset": float(a.mean()), "p50": float(q[0]), "p90": float(q[1]), "p99": float(q[2]), "max": float(q[3]),
            "max_as_factor_on_minutes_plus_1": float(np.exp(q[3])),
            "share_of_visits_with_zero_offset": float(np.mean(a == 0.0)),
            "note": "no cap on the offset is pre-registered and none is applied (see the risk note in the README)"}


def evaluate_arms(rows: pd.DataFrame, replay: dict, settings: dict, boot: nn.ClusterBootstrap) -> dict:
    y = rows[TARGET].to_numpy(float)
    arms = {"i_static_no_offsets": (replay["i_lo"], replay["i_hi"], replay["i_med"]),
            "ii_static_with_offsets": (replay["ii_lo"], replay["ii_hi"], replay["med_offset"]),
            "iii_offsets_with_aci": (replay["iii_lo"], replay["iii_hi"], replay["med_offset"])}
    ref_width = replay["i_hi"] - replay["i_lo"]
    min_gain, acc = settings["verdict"]["min_relative_gain"], settings["acceptance"]
    out = {}
    for arm, (lo, hi, med) in arms.items():
        entry = cc.evaluate_method(lo, hi, y, rows, boot, settings, ref_width)
        width = entry.pop("width")
        entry["width"] = {"mean": width["mean"], "median": width["median"], "mean_ratio_vs_arm_i": width["mean_ratio_vs_additive"],
                          "median_ratio_vs_arm_i": width["median_ratio_vs_additive"]}
        entry["name"] = ARM_NAMES[arm]
        entry["mae_minutes"] = boot.mean(np.abs(med - y))
        entry["paired_vs_arm_i"] = None if arm == ARMS[0] else nn.compare(med, replay["i_med"], y, boot, min_gain)
        inside = ((y >= lo) & (y <= hi)).astype(float)
        entry["by_prior_visits_at_hospital"] = prior_visit_table(
            inside, hi - lo, replay["prior"], None if arm == ARMS[0] else replay["offset"])
        worst = entry["worst_triage_group"]
        entry["against_7_4_numbers"] = {
            "worst_triage_group_coverage": worst["coverage"] if worst else None, "worst_triage_group_met": bool(worst and worst["meets"]),
            "marginal_coverage": entry["marginal"]["coverage"], "marginal_in_band": entry["marginal"]["in_band"],
            "share_hospitals_below_floor": entry["by_hospital"]["share_below_floor"],
            "hospital_criterion_max": acc["share_below_floor_max"],
            "hospital_criterion_met": bool(entry["by_hospital"]["share_below_floor"] <= acc["share_below_floor_max"]),
            "note": "reported factually; this secondary analysis is NOT the 7.4 verdict (Amendment V4-1 (ii), (iii))"}
        out[arm] = entry
    iii_hit = replay["iii_hit"]
    per_hospital = pd.Series(iii_hit).groupby(rows["hospital"].astype("int64").to_numpy()).sum()
    out["iii_offsets_with_aci"]["aci"] = {"bound_hits": int(iii_hit.sum()), "bound_hits_per_1000_visits": float(1000 * iii_hit.mean()),
                                          "share_of_hospitals_with_a_hit": float((per_hospital > 0).mean()),
                                          "share_of_visits_on_group_path": float(replay["iii_group_path"].mean())}
    return out


# ----------------------------------------------------------------------------------------------------------- the run
def run(frame: pd.DataFrame, settings: dict) -> dict:
    """The whole analysis on a frame (the real 2019 file, or a tiny fake frame in the tests)."""
    ev = settings["evaluation"]
    frame = frame.reset_index(drop=True)
    outer = list(GroupKFold(n_splits=ev["n_splits"]).split(frame, groups=frame["hospital"].astype("int64")))
    rng = np.random.default_rng(ev["seed"])
    parts, replays, folds, oof_ids, oof_res = [], [], [], [], []
    for k, (tr, te) in enumerate(outer, start=1):
        train, test = frame.iloc[tr], frame.iloc[te].reset_index(drop=True)
        ccraw = cc.fit_cross_conformal_fold(train, test, settings)
        comp = fold_r(ccraw, train)
        r = comp["r"]
        replays.append(replay_fold(ccraw, test, r, settings, rng))
        oof_ids.append(test["hospital"].astype("int64").to_numpy())
        oof_res.append(log_residual(test[TARGET].to_numpy(float), ccraw["test"][:, 1]))
        folds.append({"fold": k, "r": r, "n_training_hospitals": comp["n_units"], "n_training_residuals": comp["n_residuals"],
                      "tau2": comp["tau2"], "sigma2": comp["sigma2"], "n0": comp["n0"],
                      "n_test_hospitals": int(test["hospital"].nunique()), "n_test_rows": int(len(test)),
                      "estimated_from": "the training hospitals' out-of-fold log residuals only (never the test hospitals)"})
        parts.append(te)
        print(f"fold {k}/{ev['n_splits']} done (r = {r:.4f})", file=sys.stderr, flush=True)
    order = np.concatenate(parts)
    rows = frame.iloc[order].reset_index(drop=True)
    replay = {key: np.concatenate([r[key] for r in replays]) for key in replays[0]}
    boot = nn.ClusterBootstrap(rows["hospital"].astype("int64").to_numpy(), ev["bootstrap"]["resamples"], ev["bootstrap"]["seed"])
    arms = evaluate_arms(rows, replay, settings, boot)
    all_comp = variance_components(np.concatenate(oof_ids), np.concatenate(oof_res))
    return {
        "stage": "v4_offset_replay", "amendment": "V4-1 (iii)", "secondary_analysis": True, "label": LABEL, "year": YEAR,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": {"n_rows": int(len(rows)), "n_hospitals": int(rows["hospital"].nunique()), "development_data_only": True,
                 "sealed_years_read": False, "synth_v2_used": False},
        "settings": {k: settings[k] for k in ("evaluation", "endpoints", "acceptance", "calibration", "design", "native", "serving",
                                              "verdict", "sources")},
        "replay_order": {"seed": ev["seed"], "description": "outer folds: GroupKFold by hospital; within a fold the test hospitals "
                         "are taken in ascending code and each one's visits in a seeded random order; the hospital's state "
                         "starts empty (a cold start)"},
        "r": {"all_development": all_comp["r"], "all_development_components": all_comp,
              "all_development_basis": "the outer out-of-fold residuals of all development hospitals (each hospital's "
                                       "residuals come from a model that never saw that hospital)",
              "per_fold": folds, "frozen_value_for_S5_S7": all_comp["r"]},
        "arms": arms, "offsets": offset_summary(replay["offset"]),
        "hospital_criterion": {arm: arms[arm]["against_7_4_numbers"]["hospital_criterion_met"] for arm in ARMS},
        "notes": ["This is the Amendment V4-1 (iii) secondary analysis, not the section 7.4 criterion; section 7.4 stays the static, "
                  "cold-start grouped CV.",
                  "It assumes exchangeable visit order within a hospital (NHAMCS has no day of month). The per-hospital state models "
                  "ONE deployment per site; the serving calibration keys carry no unit.",
                  "Hospital-cluster bootstrap intervals are CONDITIONAL ON THE FITTED CALIBRATION DRAW: they resample test hospitals "
                  "only and understate the uncertainty from which hospitals calibrated (Amendment V4-1 (vi)).",
                  "Arms (i) and (ii) use a static calibration set; arm (iii) uses the serving window and updates it, so (iii) vs (ii) "
                  "mixes the effect of ACI with the effect of the moving window.",
                  "Calibration scores of the training hospitals are computed WITHOUT offsets (they have no replay history); the "
                  "offset-adjusted score joins the window only for the replayed hospital.",
                  "The median of an arm is its median quantile as shown: arm (i) the model's p50, arms (ii) and (iii) the p50 after the "
                  "offset. MAE is in minutes.",
                  "No cap on the offset is pre-registered and none is applied: a hospital whose first visits are extreme can move its "
                  "whole range. The offset size is reported above.",
                  "Metrics are unweighted (individual waits); no survey weights."]}


# --------------------------------------------------------------------------------------------------------- the files
def r_payload(result: dict) -> dict:
    r = result["r"]
    return {"r": r["all_development"], "name": "r = tau^2 / sigma^2 (variance-component ratio of the unit log residuals)",
            "frozen_for": "S5 and S7 (frozen: the unit offsets use this value from now on; it is not re-estimated)",
            "development_data_statement": DATA_STATEMENT, "label": LABEL, "year": YEAR,
            "estimated_on": r["all_development_basis"], "components": r["all_development_components"],
            "per_fold_r": [{"fold": f["fold"], "r": f["r"]} for f in r["per_fold"]],
            "per_fold_note": "each fold's r was estimated from that fold's training hospitals only and was used to replay that "
                             "fold's test hospitals",
            "created_utc": result["created_utc"], "source": "src/opd/cli/v4_offset_replay.py",
            "ledger_event": "shrinkage_r_frozen (appended after this file was written; it records this file's sha256)"}


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _ci(m: dict, nd: int = 3, key: str = "mean") -> str:
    return f"{m[key]:.{nd}f} [{m['ci_low']:.{nd}f}, {m['ci_high']:.{nd}f}]"


def render_readme(result: dict) -> str:
    """The README, generated from the JSON dict only (no number is typed by hand)."""
    arms, r, data, off = result["arms"], result["r"], result["data"], result["offsets"]
    ep = result["settings"]["endpoints"]
    lines = [
        "# V4 offset replay (S4): unit offsets and cold start, secondary analysis", "", f"**{result['label']}**", "",
        f"Development data only: NHAMCS {result['year']}, {data['n_rows']} visits with a recorded wait, {data['n_hospitals']} "
        "hospitals. The sealed final-test years (2020-2022) and `synth_v2` are not used. Nothing here describes an Indian outpatient "
        "clinic. Generated from `offset_replay.json` only; nothing was tuned (values come from `config/v4/*.yaml`).", "",
        "## What this is, and what it is not", "",
        "- It is the pre-specified SECONDARY analysis of Amendment V4-1 (iii). It is NOT the section 7.4 criterion: 7.4 stays the "
        "static, cold-start grouped cross-validation (Amendment V4-1 (ii)) and no arm here is used for eligibility.",
        "- It assumes the visits of one hospital are exchangeable in time (NHAMCS has no day of month), so the replay order is a seeded "
        f"random order (seed {result['replay_order']['seed']}).",
        "- The state is per hospital and starts empty, so every hospital begins as a cold start (offset 0, pooled margin where its "
        "group is small). This models one deployment per site: the serving calibration keys carry no unit.",
        "- Order of operations: offset on all three log quantiles, then the Mondrian log margin by triage, then bounded ACI; the stored "
        "score is computed on the offset-adjusted quantiles. Offset = k * EWMA(log residual of the pre-offset median), "
        "k = n r / (n r + 1), unit = hospital.", "",
        "## The variance-component ratio r", "",
        f"r = tau^2 / sigma^2 on ALL development hospitals (outer out-of-fold residuals): **{r['all_development']:.4f}** "
        f"(tau^2 {r['all_development_components']['tau2']:.4f}, sigma^2 {r['all_development_components']['sigma2']:.4f}, "
        f"n0 {r['all_development_components']['n0']:.1f}, {r['all_development_components']['n_units']} hospitals, "
        f"{r['all_development_components']['n_residuals']} residuals). This is the value written to `shrinkage_r.json` and frozen "
        "for S5 and S7.", "",
        "| fold | r used in the replay | training hospitals | tau^2 | sigma^2 | test hospitals | test rows |", "|---|---|---|---|---|---|---|"]
    for f in r["per_fold"]:
        lines.append(f"| {f['fold']} | {f['r']:.4f} | {f['n_training_hospitals']} | {f['tau2']:.4f} | {f['sigma2']:.4f} | "
                     f"{f['n_test_hospitals']} | {f['n_test_rows']} |")
    lines += ["", "Each fold's r comes from that fold's TRAINING hospitals' out-of-fold residuals only; the test hospitals' residuals are "
              "never used for r.", "", f"## Results ({CI_LABEL})", "",
              "| arm | marginal coverage [95% CI] | worst triage group (n >= 100) | hospitals below "
              f"{ep['hospital_coverage_floor']:.2f} (median rows per hospital) | mean width min | width ratio vs (i) | "
              "interval score [95% CI] | MAE of the median, min [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        a = arms[arm]
        w, hs = a["worst_triage_group"], a["by_hospital"]
        lines.append(f"| {ARM_SHORT[arm]} | {_ci(a['marginal'], key='coverage')} | "
                     + (f"{w['coverage']:.3f} (triage {w['slice']}, n = {w['n']})" if w else "none with n >= 100")
                     + f" | {_pct(hs['share_below_floor'])} ({hs['median_rows_per_hospital']:.0f}) | {a['width']['mean']:.1f} | "
                     f"{a['width']['mean_ratio_vs_arm_i']:.3f} | {_ci(a['interval_score'], 1)} | {_ci(a['mae_minutes'], 2)} |")
    lines += ["", "Paired MAE difference against arm (i) (negative = better; verdict rule of protocol section 6: BETTER needs the CI "
              f"upper bound below 0 and a relative gain of at least {_pct(result['settings']['verdict']['min_relative_gain'])}):", "",
              "| arm | MAE difference min [95% CI] | relative change | verdict | CI half-width min |", "|---|---|---|---|---|"]
    for arm in ARMS[1:]:
        c = arms[arm]["paired_vs_arm_i"]
        lines.append(f"| {ARM_SHORT[arm]} | {c['delta']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}] | "
                     f"{_pct(-c['relative_improvement'])} | {c['verdict']} | {c['ci_half_width']:.3f} |")
    lines += ["", "NO DETECTABLE DIFFERENCE means differences smaller than the CI half-width cannot be detected.", "",
              "## The hospital criterion, stated factually", "",
              f"The share of hospitals with coverage below {ep['hospital_coverage_floor']:.2f} must be at most "
              f"{_pct(result['settings']['acceptance']['share_below_floor_max'])} for section 7.4. In this secondary analysis:", ""]
    for arm in ARMS:
        n = arms[arm]["against_7_4_numbers"]
        lines.append(f"- {ARM_SHORT[arm]}: {_pct(n['share_hospitals_below_floor'])} of hospitals below the floor; the criterion is "
                     f"{'MET' if n['hospital_criterion_met'] else 'NOT MET'} (reported for information; marginal coverage "
                     f"{n['marginal_coverage']:.3f}, in band {'yes' if n['marginal_in_band'] else 'no'}; worst triage group "
                     f"{'met' if n['worst_triage_group_met'] else 'not met'}).")
    lines += ["", "## Coverage by the number of prior visits seen at the hospital", "",
              "Visit index within the hospital's replay order (0 = the first visit, a cold start). Descriptive; no CI.", "",
              "| prior visits | n visits | " + " | ".join(f"{ARM_SHORT[a]} coverage" for a in ARMS)
              + " | mean abs log offset (arms ii, iii) |", "|---|---|" + "---|" * (len(ARMS) + 1)]
    for i, row in enumerate(arms[ARMS[0]]["by_prior_visits_at_hospital"]):
        cells = [arms[a]["by_prior_visits_at_hospital"][i]["coverage"] for a in ARMS]
        offset = arms[ARMS[1]]["by_prior_visits_at_hospital"][i]["mean_abs_log_offset"]
        lines.append(f"| {row['bin']} | {row['n']} | " + " | ".join("n/a" if c is None else f"{c:.3f}" for c in cells)
                     + f" | {'n/a' if offset is None else f'{offset:.3f}'} |")
    lines += ["", "## Coverage by true-wait band", "",
              "Conditional on the outcome: it shows where misses sit; it is not a calibration test and no conformal method can "
              "guarantee it (Barber et al.).", "",
              "| true wait (min) | n | " + " | ".join(f"{ARM_SHORT[a]}" for a in ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
    for i, row in enumerate(arms[ARMS[0]]["by_true_wait_band"]):
        lines.append(f"| {row['slice']} | {row['n']} | " + " | ".join(f"{arms[a]['by_true_wait_band'][i]['coverage']:.3f}" for a in ARMS) + " |")
    aci = arms["iii_offsets_with_aci"]["aci"]
    lines += ["", "## Size of the offsets and the missing cap", "",
              f"Mean absolute log offset {off['mean_abs_log_offset']:.3f}; median {off['p50']:.3f}, 90th percentile {off['p90']:.3f}, "
              f"99th percentile {off['p99']:.3f}, maximum {off['max']:.3f} (a factor of {off['max_as_factor_on_minutes_plus_1']:.2f} on "
              f"wait + 1 minute). {_pct(off['share_of_visits_with_zero_offset'])} of visits had offset exactly 0 (a hospital's first visit).",
              "", "**Risk.** No cap on the offset is pre-registered and none is added. The offset is k times a mean of raw log "
              "residuals, so a unit whose first outcomes are unusual (a surge, a data-entry error, a few very long waits) shifts all "
              "its ranges until the EWMA recovers, and k rises towards 1 as outcomes accumulate. The shrinkage only limits this for "
              "units with few outcomes.", "",
              f"ACI (arm iii): {aci['bound_hits']} bound hits ({aci['bound_hits_per_1000_visits']:.1f} per 1000 visits), "
              f"{_pct(aci['share_of_hospitals_with_a_hit'])} of hospitals with at least one; "
              f"{_pct(aci['share_of_visits_on_group_path'])} of visits used the group (triage) margin.", "", "## Notes", ""]
    lines += [f"- {n}" for n in result["notes"]] + [""]
    return "\n".join(lines)


def write_outputs(result: dict, out_dir: Path) -> dict[str, Path]:
    """The JSON files, then the README rendered from the JSON file as read back. Refuses to overwrite (exit 5)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"replay": out_dir / REPLAY_FILE, "r": out_dir / R_FILE, "readme": out_dir / README_FILE}
    existing = [p.name for p in paths.values() if p.exists()]
    if existing:
        raise Refused(5, f"refused: {', '.join(existing)} already exist; r is frozen once and the files are kept unchanged")
    nn.write_json(paths["replay"], result)
    nn.write_json(paths["r"], r_payload(result))
    paths["readme"].write_text(render_readme(json.loads(paths["replay"].read_text(encoding="utf-8"))), encoding="utf-8")
    return paths


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_in_ledger(root: Path, result: dict, paths: dict[str, Path]) -> dict:
    """Append the ``shrinkage_r_frozen`` event (the very last step of a successful run). Old entries stay a byte-identical
    prefix of the file; the check is made here and reported."""
    path = ledger.ledger_path(root)
    before = path.read_bytes()
    entry = ledger.append(
        "shrinkage_r_frozen", sha256_of_protocol=ledger.file_sha256(root / "docs" / "EVALUATION_PROTOCOL_V4.md"),
        reason="r = tau^2/sigma^2 of the S4 unit offsets, estimated on development data only and frozen for S5 and S7",
        details={"r": result["r"]["all_development"], "source_file": f"results/v4/{R_FILE}",
                 "source_file_sha256": sha256_bytes(paths["r"]), "development_data_statement": DATA_STATEMENT,
                 "per_fold_r": [f["r"] for f in result["r"]["per_fold"]], "year": YEAR,
                 "offset_replay_json_sha256": sha256_bytes(paths["replay"])}, root=root)
    after = path.read_bytes()
    prefix = before[: before.rindex(b"]")].rstrip()
    return {"entry": entry, "sha256_before": hashlib.sha256(before).hexdigest(), "sha256_after": hashlib.sha256(after).hexdigest(),
            "entries_before": len(json.loads(before)), "entries_after": len(json.loads(after)),
            "old_entries_byte_identical_prefix": bool(after.startswith(prefix))}


def refuse_if_frozen(root: Path, out_dir: Path) -> None:
    if ledger.has_event("shrinkage_r_frozen", root) or (out_dir / R_FILE).exists() or (out_dir / REPLAY_FILE).exists():
        raise Refused(5, "refused: r is already frozen (ledger event or output files exist); it is frozen once and not re-estimated")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=YEAR, help="only 2019 is accepted (development data)")
    parser.add_argument("--out", default="results/v4")
    parser.add_argument("--stage", choices=("run", "readme"), default="run")
    args = parser.parse_args(argv)
    try:
        year = require_development_year(args.year)              # before any file is opened
        root = project_root()
        out_dir = root / args.out
        if args.stage == "readme":
            result = json.loads((out_dir / REPLAY_FILE).read_text(encoding="utf-8"))
            (out_dir / README_FILE).write_text(render_readme(result), encoding="utf-8")
            return 0
        cc.require_amendment_recorded(root)
        refuse_if_frozen(root, out_dir)
        if not nhamcs.available(year):
            print(f"NHAMCS {year} files not found under {nhamcs.data_dir()}", file=sys.stderr)
            return 4
        result = run(nhamcs.load_visits(year=year, stage="development"), load_settings(root))
        paths = write_outputs(result, out_dir)
        frozen = freeze_in_ledger(root, result, paths)
    except Refused as refusal:
        print(str(refusal), file=sys.stderr)
        return refusal.code
    print(json.dumps({"r_all_development": result["r"]["all_development"], "per_fold_r": [f["r"] for f in result["r"]["per_fold"]],
                      "hospital_criterion_met": result["hospital_criterion"],
                      "ledger": {k: v for k, v in frozen.items() if k != "entry"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
