"""V4 exceedance check on REAL development data: how good is P(wait > t), and does the long-wait warning work?

    python -m opd.cli.v4_exceedance_check                  # runs, writes results/v4/exceedance_check.json and .md
    python -m opd.cli.v4_exceedance_check --stage readme   # re-renders exceedance_check.md from the JSON only

DEVELOPMENT DATA ONLY: CDC NHAMCS 2019 (US emergency departments) through ``opd.data.nhamcs.load_visits()``. Any other
year is refused (exit 2) before a file is opened: 2020-2022 are sealed final-test data. This is not an Indian outpatient
clinic and not any specific hospital. Docs: ``docs/EVALUATION_PROTOCOL_V4.md`` (1, 5 S7, 11).

Design (no tuning: every constant comes from ``config/v4/*.yaml`` or ``config/nhamcs_native.yaml``; the extra threshold of
200 minutes is a reported extra, not a tuned value):

- 5-fold GroupKFold by hospital (the folds of ``nhamcs_native``). Inside each training set 25% of the training hospitals
  (stratified by region, seed 20261128) are held back: the classifiers and the range model never see them, and they
  calibrate (isotonic maps for the classifiers, the Mondrian log-CQR margin for the range).
- Features: the native NHAMCS set of ``nhamcs_native.make_features`` (no queue column exists in this survey).
- One HistGradientBoostingClassifier per threshold (60, 120 and, as an extra, 200 minutes; hyperparameters from
  ``config/v4/candidates.yaml`` exceedance_classifier), isotonic calibration, clamping to the shown range
  (``opd.models.exceedance``). The shown range is the V4 one: raw quantiles (ridge on log(y + 1) plus boosted quantile heads)
  with a Mondrian log-CQR margin by triage level.
- Scores are pooled over the out-of-fold test rows. Confidence intervals: hospital-cluster bootstrap (10000 resamples, seed
  20261128), conditional on the fitted calibration draw (it does not include the uncertainty of which hospitals were held back).
- The long-wait warning is ``P(wait > 120) >= 0.2`` (``config/v4/serving.yaml``), applied to the clamped probability.

Exit codes: 0 ran; 2 refused (a year other than 2019); 4 the CDC 2019 files are not on this machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from opd.calibration.mondrian import MondrianCQR, triage_group, v4_calibration_config
from opd.cli import nhamcs_native as nn
from opd.config import project_root
from opd.data import nhamcs
from opd.models.exceedance import ExceedanceModel, exceedance_settings, threshold_key

TARGET = nhamcs.TARGET
YEAR = nhamcs.BASE_YEAR
EXTRA_THRESHOLDS = (200.0,)                     # reported in addition to the configured thresholds
TRUTH_THRESHOLDS = (120.0, 200.0)               # the warning is scored against true waits above these
LABEL = ("REAL DATA: US emergency departments, CDC NHAMCS 2019, development data "
         "(not an Indian outpatient clinic, not any specific hospital)")
CI_LABEL = "conditional on the fitted calibration draw (hospital-cluster bootstrap; the hospitals held back for calibration are not resampled)"
OUT_JSON = "results/v4/exceedance_check.json"
OUT_MD = "results/v4/exceedance_check.md"
DECILES = 10


class Refused(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def require_development_year(year: int) -> int:
    """Only NHAMCS 2019 is development data. Called before any file is opened."""
    if int(year) != YEAR:
        raise Refused(2, f"refused: year {year}. This check reads development data only (NHAMCS {YEAR}); 2020-2022 are sealed "
                         "final-test data and are never read here.")
    return YEAR


# ------------------------------------------------------------------------------------------------------- settings
def _yaml(root: Path, rel: str) -> dict:
    return yaml.safe_load((root / rel).read_text(encoding="utf-8"))


def load_settings(root: Path | None = None) -> dict:
    """Every constant of the check, read from the registered config files."""
    root = root or project_root()
    ev, native = _yaml(root, "config/v4/evaluation.yaml")["nhamcs"], _yaml(root, "config/nhamcs_native.yaml")
    serving, ex = _yaml(root, "config/v4/serving.yaml"), exceedance_settings(root)
    thresholds = sorted({*ex["thresholds"], *EXTRA_THRESHOLDS})
    return {
        "n_splits": ev["n_splits"], "seed": ev["seed"], "calibration_hospital_share": ev["calibration_hospital_share"],
        "bootstrap": {"reps": ev["bootstrap"]["resamples"], "seed": ev["bootstrap"]["seed"]},
        "thresholds": thresholds, "configured_thresholds": ex["thresholds"], "extra_thresholds": list(EXTRA_THRESHOLDS),
        "hgb": ex["hgb"], "alpha": v4_calibration_config(root)["alpha"],
        "log_offset": v4_calibration_config(root)["log_transform"]["offset"],
        "min_group_n": v4_calibration_config(root)["mondrian"]["min_group_n"],
        "long_wait": {"threshold_minutes": float(serving["long_wait_threshold_minutes"]),
                      "probability_threshold": float(serving["long_wait_probability_threshold"])},
        "truth_thresholds": list(TRUTH_THRESHOLDS),
        "native": {k: native[k] for k in ("features", "models", "seed")},
        "sources": {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in
                    ("config/v4/serving.yaml", "config/v4/candidates.yaml", "config/v4/evaluation.yaml",
                     "config/nhamcs_native.yaml", "src/opd/models/exceedance.py", "src/opd/cli/v4_exceedance_check.py")},
    }


# ------------------------------------------------------------------------------------------------------- one fold
def fit_fold(train: pd.DataFrame, test: pd.DataFrame, settings: dict) -> dict:
    """Exceedance probabilities (raw and clamped), the shown range and the training base rates for one fold's test rows."""
    native, seed = settings["native"], settings["seed"]
    qs = native["models"]["quantiles"]
    y = train[TARGET].to_numpy(float)
    x_train, x_test = nn.make_features(train), nn.make_features(test)
    fit_ids, cal_ids = nn.split_hospitals(train, settings["calibration_hospital_share"], seed)
    if len(cal_ids) < 1 or len(fit_ids) < 1:
        raise ValueError("not enough hospitals to hold back a calibration set")
    hospital = train["hospital"].astype("int64").to_numpy()
    fit_mask = np.isin(hospital, fit_ids)
    x_fit, y_fit, x_cal, y_cal = x_train[fit_mask], y[fit_mask], x_train[~fit_mask], y[~fit_mask]

    # the shown range: raw quantiles on the fitting hospitals, Mondrian log-CQR by triage from the calibration hospitals
    base = nn.make_pipeline(native, Ridge(alpha=native["models"]["ridge_alpha"])).fit(x_fit, np.log1p(y_fit))

    def base_minutes(x):
        return np.clip(np.expm1(base.predict(x)), 0, None)

    residual = y_fit - base_minutes(x_fit)
    heads = [nn.make_pipeline(native, nn._hgb(native, loss="quantile", quantile=q)).fit(x_fit, residual) for q in qs]

    def quantiles(x):
        b = base_minutes(x)
        return np.sort(np.clip(np.column_stack([b + h.predict(x) for h in heads]), 0, None), axis=1)

    q_cal, q_test = quantiles(x_cal), quantiles(x_test)
    groups_cal = np.array([triage_group(v) for v in train.loc[~fit_mask, "triage"].to_numpy()], dtype=object)
    groups_test = np.array([triage_group(v) for v in test["triage"].to_numpy()], dtype=object)
    mondrian = MondrianCQR(settings["alpha"], 10 ** 9, settings["log_offset"], settings["min_group_n"]).fit(
        q_cal[:, 0], q_cal[:, 2], y_cal, groups_cal)
    low, high, _ = mondrian.interval(q_test[:, 0], q_test[:, 2], groups_test)

    # the exceedance classifiers: same rows as the range model, calibration rows = the held-back hospitals
    model = ExceedanceModel(settings["thresholds"], settings["hgb"], seed=seed)
    model.fit(x_fit, y_fit, x_cal, y_cal, fit_ids=hospital[fit_mask], cal_ids=hospital[~fit_mask])
    result = model.predict(x_test, low, high)
    return {"raw": result.raw.to_numpy(), "clamped": result.clamped.to_numpy(), "low": np.asarray(low), "high": np.asarray(high),
            "train_base_rate": np.array([float(np.mean(y > t)) for t in settings["thresholds"]]),
            "head_kinds": model.head_kinds(), "n_fit_hospitals": int(len(fit_ids)), "n_cal_hospitals": int(len(cal_ids)),
            "n_cal_rows": int((~fit_mask).sum())}


# ------------------------------------------------------------------------------------------------------- statistics
def weighted_auc(inverse: np.ndarray, n_unique: int, y: np.ndarray, weights: np.ndarray) -> float:
    """AUC with row weights and exact tie handling (ties count one half). ``inverse`` maps each row to its unique score
    (ascending), as ``np.unique(score, return_inverse=True)`` gives."""
    pos = np.bincount(inverse, weights=weights * y, minlength=n_unique)
    neg = np.bincount(inverse, weights=weights * (1.0 - y), minlength=n_unique)
    w_pos, w_neg = pos.sum(), neg.sum()
    if w_pos <= 0 or w_neg <= 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (w_pos * w_neg))


def auc_with_ci(score: np.ndarray, y: np.ndarray, boot: nn.ClusterBootstrap) -> dict:
    """AUC and a hospital-cluster bootstrap percentile interval (whole hospitals resampled, so ties and clusters are kept)."""
    _, inverse = np.unique(score, return_inverse=True)
    n_unique = int(inverse.max()) + 1
    y = np.asarray(y, dtype=float)
    value = weighted_auc(inverse, n_unique, y, np.ones(len(y)))
    draws = np.empty(len(boot.index))
    for r, row in enumerate(boot.index):
        draws[r] = weighted_auc(inverse, n_unique, y, np.bincount(row, minlength=boot.n_groups)[boot.codes].astype(float))
    finite = draws[np.isfinite(draws)]
    low, high = (np.percentile(finite, [2.5, 97.5]) if len(finite) else (float("nan"), float("nan")))
    return {"value": value, "ci_low": float(low), "ci_high": float(high), "n_resamples_used": int(len(finite)),
            "n_unique_scores": n_unique}


def ratio_with_ci(numerator: np.ndarray, denominator: np.ndarray, boot: nn.ClusterBootstrap) -> dict:
    """Ratio of sums over rows (a rate) with a hospital-cluster percentile interval. ``value`` is None when the
    denominator is zero."""
    num = np.bincount(boot.codes, weights=np.asarray(numerator, float), minlength=boot.n_groups)
    den = np.bincount(boot.codes, weights=np.asarray(denominator, float), minlength=boot.n_groups)
    total_den = float(den.sum())
    if total_den <= 0:
        return {"value": None, "ci_low": None, "ci_high": None, "numerator": float(num.sum()), "denominator": 0.0}
    sums_den = den[boot.index].sum(axis=1)
    ok = sums_den > 0
    draws = num[boot.index].sum(axis=1)[ok] / sums_den[ok]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": float(num.sum() / total_den), "ci_low": float(low), "ci_high": float(high),
            "numerator": float(num.sum()), "denominator": total_den}


def skill_with_ci(model_loss: np.ndarray, reference_loss: np.ndarray, boot: nn.ClusterBootstrap) -> dict:
    """1 - mean(model loss) / mean(reference loss) with a hospital-cluster interval."""
    ratio = ratio_with_ci(model_loss, reference_loss, boot)
    if ratio["value"] is None:
        return {"value": None, "ci_low": None, "ci_high": None}
    return {"value": 1.0 - ratio["value"], "ci_low": 1.0 - ratio["ci_high"], "ci_high": 1.0 - ratio["ci_low"]}


def reliability(p: np.ndarray, y: np.ndarray, bins: int = DECILES) -> list[dict]:
    """Observed rate by decile of predicted probability (rows ranked by p; tied scores can fall in neighbouring deciles)."""
    order = pd.Series(p).rank(method="first")
    n_bins = int(min(bins, len(p)))
    decile = pd.qcut(order, n_bins, labels=False)
    frame = pd.DataFrame({"decile": decile, "p": p, "y": y})
    rows = []
    for d, group in frame.groupby("decile", sort=True):
        rows.append({"decile": int(d) + 1, "n": int(len(group)), "mean_predicted": float(group["p"].mean()),
                     "observed_rate": float(group["y"].mean()), "min_predicted": float(group["p"].min()),
                     "max_predicted": float(group["p"].max())})
    return rows


# ------------------------------------------------------------------------------------------------------- analysis
def analyse(rows: pd.DataFrame, out: dict, settings: dict) -> dict:
    """Metrics on the pooled out-of-fold predictions. ``out`` holds raw/clamped probabilities and training base rates."""
    wait = rows[TARGET].to_numpy(float)
    boot = nn.ClusterBootstrap(rows["hospital"].astype("int64").to_numpy(), settings["bootstrap"]["reps"],
                               settings["bootstrap"]["seed"])
    thresholds = settings["thresholds"]
    result: dict = {}
    for j, t in enumerate(thresholds):
        key = threshold_key(t)
        z = (wait > t).astype(float)
        raw, clamped, ref = out["raw"][:, j], out["clamped"][:, j], out["train_base_rate"][:, j]
        loss_raw, loss_clamped, loss_ref = (raw - z) ** 2, (clamped - z) ** 2, (ref - z) ** 2
        brier = {"raw": boot.mean(loss_raw), "clamped": boot.mean(loss_clamped), "reference_train_base_rate": boot.mean(loss_ref)}
        result[key] = {
            "threshold_minutes": t, "configured": t in settings["configured_thresholds"],
            "n": int(len(z)), "n_positive": int(z.sum()), "base_rate": float(z.mean()),
            "auc_raw": auc_with_ci(raw, z, boot), "auc_clamped": auc_with_ci(clamped, z, boot),
            "brier": brier,
            "brier_skill_raw": skill_with_ci(loss_raw, loss_ref, boot),
            "brier_skill_clamped": skill_with_ci(loss_clamped, loss_ref, boot),
            "clamp_changed_share": float(np.mean(~np.isclose(raw, clamped))),
            "mean_predicted_raw": float(raw.mean()), "mean_predicted_clamped": float(clamped.mean()),
            "reliability_clamped": reliability(clamped, z), "reliability_raw": reliability(raw, z),
        }
    result_warn = _warning(wait, out, settings, boot)
    return {"thresholds": result, "long_wait_warning": result_warn, "n_rows": int(len(wait)),
            "n_hospitals": int(boot.n_groups), "bootstrap": {"reps": settings["bootstrap"]["reps"],
                                                              "seed": settings["bootstrap"]["seed"], "label": CI_LABEL}}


def _warning(wait: np.ndarray, out: dict, settings: dict, boot: nn.ClusterBootstrap) -> dict:
    lw = settings["long_wait"]
    j = settings["thresholds"].index(lw["threshold_minutes"])
    flag = out["clamped"][:, j] >= lw["probability_threshold"]
    flagged = flag.astype(float)
    result = {"rule": f"P(wait > {lw['threshold_minutes']:g}) >= {lw['probability_threshold']:g} (clamped probability)",
              "threshold_minutes": lw["threshold_minutes"], "probability_threshold": lw["probability_threshold"],
              "n": int(len(wait)), "n_flagged": int(flag.sum()),
              "warning_rate": ratio_with_ci(flagged, np.ones(len(flag)), boot), "by_true_wait": {}}
    for truth in settings["truth_thresholds"]:
        positive = (wait > truth).astype(float)
        hit = flagged * positive
        result["by_true_wait"][f"gt_{int(truth)}"] = {
            "true_wait_minutes": truth, "n_true_long": int(positive.sum()), "n_flagged": int(flag.sum()),
            "n_true_positive": int(hit.sum()), "n_missed": int(positive.sum() - hit.sum()),
            "n_false_alarm": int(flagged.sum() - hit.sum()), "prevalence": float(positive.mean()),
            "sensitivity": ratio_with_ci(hit, positive, boot), "ppv": ratio_with_ci(hit, flagged, boot)}
    return result


# ------------------------------------------------------------------------------------------------------- run
def run(frame: pd.DataFrame, settings: dict) -> dict:
    frame = frame.reset_index(drop=True)
    folds, parts, pieces, infos = GroupKFold(n_splits=settings["n_splits"]), [], [], []
    for k, (tr, te) in enumerate(folds.split(frame, groups=frame["hospital"].astype("int64")), start=1):
        train, test = frame.iloc[tr], frame.iloc[te]
        fold = fit_fold(train, test, settings)
        pieces.append(fold)
        parts.append(te)
        infos.append({"fold": k, "n_train_rows": int(len(train)), "n_test_rows": int(len(test)),
                      "n_test_hospitals": int(test["hospital"].nunique()), "n_fit_hospitals": fold["n_fit_hospitals"],
                      "n_calibration_hospitals": fold["n_cal_hospitals"], "n_calibration_rows": fold["n_cal_rows"],
                      "head_kinds": fold["head_kinds"],
                      "train_base_rate": dict(zip((threshold_key(t) for t in settings["thresholds"]),
                                                  fold["train_base_rate"].tolist(), strict=True))})
    order = np.concatenate(parts)
    rows = frame.iloc[order].reset_index(drop=True)
    n = len(rows)
    out = {"raw": np.vstack([p["raw"] for p in pieces]),
           "clamped": np.vstack([p["clamped"] for p in pieces]),
           "train_base_rate": np.vstack([np.broadcast_to(p["train_base_rate"], (len(p["raw"]), len(settings["thresholds"])))
                                         for p in pieces])}
    result = analyse(rows, out, settings)
    assert result["n_rows"] == n
    result.update({
        "stage": "run", "label": LABEL, "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "year": YEAR,
        "settings": {k: v for k, v in settings.items() if k != "sources"}, "source_sha256": settings["sources"],
        "folds": infos, "wait_summary": nhamcs.describe_target(rows),
        "unweighted": True, "note": "metrics are unweighted (individual waits); national estimates would need PATWT"})
    return result


# ------------------------------------------------------------------------------------------------------- report
def _f(v, nd: int = 3) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def _ci(m: dict, nd: int = 3) -> str:
    return f"{_f(m['value'], nd)} [{_f(m['ci_low'], nd)}, {_f(m['ci_high'], nd)}]"


def _pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _skill_verdict(skill: dict) -> str:
    if skill["value"] is None:
        return "not computable"
    if skill["ci_low"] > 0:
        return "better than the base rate (CI above 0)"
    if skill["ci_high"] < 0:
        return "WORSE than the base rate (CI below 0)"
    return "not distinguishable from the base rate (CI includes 0)"


def render_md(result: dict) -> str:
    s, lw, th = result["settings"], result["long_wait_warning"], result["thresholds"]
    lines = [
        "# V4 exceedance check: P(wait > t) and the long-wait warning", "", f"**{LABEL}**", "",
        f"Development data only: NHAMCS {result['year']}, {result['n_rows']} visits with a recorded wait, "
        f"{result['n_hospitals']} hospitals. The sealed final-test years (2020-2022) and `synth_v2` are not used here. "
        "Nothing in this file describes an Indian outpatient clinic. Generated from `exceedance_check.json` only; nothing was "
        "tuned (thresholds, the 0.2 warning level and the classifier settings come from `config/v4/*.yaml`; 200 minutes is an "
        "extra reported threshold).", "",
        f"Method: {s['n_splits']}-fold grouped cross-validation by hospital; in each training set {_pct(s['calibration_hospital_share'])} of "
        f"the hospitals (stratified by region, seed {s['seed']}) are held back: the classifiers and the range model never see them, "
        "and they calibrate (isotonic maps; Mondrian log-CQR margin by triage for the shown range). One "
        "HistGradientBoostingClassifier per threshold on the native NHAMCS features (age, hour, month, region, metro, weekday, sex, "
        "ambulance, triage, injury). Scores are pooled over the out-of-fold test rows and are unweighted. "
        f"Confidence intervals: hospital-cluster bootstrap, {result['bootstrap']['reps']} resamples, seed {result['bootstrap']['seed']}, "
        f"**{CI_LABEL}**.", "",
        "## What this can and cannot show", "",
        "- NHAMCS has NO queue columns (no patients ahead, no staffing, no consult time). The classifiers see only who the patient "
        "is and when they arrived, so discrimination between long and short waits is expected to be weak. The numbers below are "
        "what they are; nothing here was tuned to improve them.",
        "- A probability is a way to communicate the tail, not a guarantee for any patient. Coverage for waits that turn out long "
        "cannot be guaranteed by any distribution-free method (protocol section 1).",
        "- Hospitals are not exchangeable; the hospital-cluster intervals have about "
        f"{result['n_hospitals']} clusters and understate the uncertainty from the calibration draw.", "",
        "## Discrimination and Brier score", "",
        "AUC: probability that a random visit with a wait above t gets a higher predicted probability than one without "
        "(0.5 = no discrimination). Brier skill: 1 - Brier / Brier of the reference that always predicts the TRAINING base rate "
        "of that fold (0 = no better than the base rate, negative = worse). 'clamped' is what the API serves (after the range clamp).", "",
        "| threshold (min) | n above | base rate | AUC clamped [95% CI] | AUC raw [95% CI] | Brier raw | Brier clamped | Brier of base rate | skill raw [95% CI] | skill clamped [95% CI] | verdict (skill clamped) |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in th.values():
        b = m["brier"]
        lines.append(f"| {m['threshold_minutes']:g}{'' if m['configured'] else ' (extra)'} | {m['n_positive']} of {m['n']} | {_pct(m['base_rate'])} | "
                     f"{_ci(m['auc_clamped'])} | {_ci(m['auc_raw'])} | {_f(b['raw']['mean'], 4)} | {_f(b['clamped']['mean'], 4)} | "
                     f"{_f(b['reference_train_base_rate']['mean'], 4)} | {_ci(m['brier_skill_raw'], 4)} | "
                     f"{_ci(m['brier_skill_clamped'], 4)} | {_skill_verdict(m['brier_skill_clamped'])} |")
    lines += ["", "Effect of the clamp (the range-consistency rule; p >= 0.9 when t <= low, p <= 0.1 when t >= high, then non-increasing in t):", "",
              "| threshold (min) | share of rows changed by the clamp | mean P raw | mean P clamped | observed rate |", "|---|---|---|---|---|"]
    for m in th.values():
        lines.append(f"| {m['threshold_minutes']:g} | {_pct(m['clamp_changed_share'])} | {_f(m['mean_predicted_raw'], 4)} | "
                     f"{_f(m['mean_predicted_clamped'], 4)} | {_f(m['base_rate'], 4)} |")
    lines += ["", "## Reliability by decile of predicted probability (clamped, as served)", "",
              "Rows are ranked by predicted probability and cut into ten groups of equal size; tied scores can fall in neighbouring groups. n per group is shown.", ""]
    for m in th.values():
        lines += [f"Threshold {m['threshold_minutes']:g} min:", "", "| decile | n | mean predicted | observed rate | predicted range |", "|---|---|---|---|---|"]
        for r in m["reliability_clamped"]:
            lines.append(f"| {r['decile']} | {r['n']} | {_f(r['mean_predicted'], 3)} | {_f(r['observed_rate'], 3)} | "
                         f"{_f(r['min_predicted'], 3)} to {_f(r['max_predicted'], 3)} |")
        lines.append("")
    lines += [f"## The long-wait warning: {lw['rule']}", "",
              f"Warning rate: {_pct(lw['warning_rate']['value'])} of visits ({lw['n_flagged']} of {lw['n']}; 95% CI "
              f"{_pct(lw['warning_rate']['ci_low'])} to {_pct(lw['warning_rate']['ci_high'])}). Sensitivity: share of the visits with a "
              "long wait that got the warning. Positive predictive value (PPV): share of warned visits whose wait was long.", "",
              "| true wait above (min) | visits with a long wait | warned | true positives | missed | false alarms | prevalence | sensitivity [95% CI] | PPV [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
    for w in lw["by_true_wait"].values():
        lines.append(f"| {w['true_wait_minutes']:g} | {w['n_true_long']} | {w['n_flagged']} | {w['n_true_positive']} | {w['n_missed']} | "
                     f"{w['n_false_alarm']} | {_pct(w['prevalence'])} | {_ci(w['sensitivity'])} | {_ci(w['ppv'])} |")
    lines += ["", "## Plain reading (generated from the numbers above)", ""]
    for m in th.values():
        a, k = m["auc_clamped"], m["brier_skill_clamped"]
        lines.append(f"- More than {m['threshold_minutes']:g} min: AUC {_f(a['value'])} (0.5 means no discrimination); Brier skill "
                     f"{_f(k['value'], 4)} versus always predicting the training base rate: {_skill_verdict(k)}.")
    for w in lw["by_true_wait"].values():
        sens, ppv = w["sensitivity"]["value"], w["ppv"]["value"]
        lift = f"{ppv / w['prevalence']:.2f} times the prevalence" if ppv is not None and w["prevalence"] else "n/a"
        lines.append(f"- The warning against true waits above {w['true_wait_minutes']:g} min: it flags {_pct(lw['warning_rate']['value'])} "
                     f"of visits, catches {_pct(sens)} of the long waits (misses {w['n_missed']} of {w['n_true_long']}), and "
                     f"{_pct(ppv)} of the warned visits had a long wait ({lift}).")
    lines += ["", "## Fold information", "",
              "| fold | train rows | test rows | test hospitals | fitting hospitals | calibration hospitals | calibration rows |", "|---|---|---|---|---|---|---|"]
    for f in result["folds"]:
        lines.append(f"| {f['fold']} | {f['n_train_rows']} | {f['n_test_rows']} | {f['n_test_hospitals']} | {f['n_fit_hospitals']} | "
                     f"{f['n_calibration_hospitals']} | {f['n_calibration_rows']} |")
    lines += ["", "## Limits", "",
              "- US emergency departments, one 4-week window per hospital; not an Indian outpatient clinic and not any specific hospital.",
              "- Unweighted; no survey weights. No queue information exists, so a clinic model with queue features is not tested here.",
              "- Confidence intervals " + CI_LABEL + ".",
              "- The 0.2 warning level and the thresholds were fixed in `config/v4/serving.yaml` before this check and were not tuned on it.", ""]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------- main
def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V4 exceedance check (REAL DATA, NHAMCS 2019 development data only)")
    parser.add_argument("--stage", choices=["run", "readme"], default="run")
    parser.add_argument("--year", type=int, default=YEAR, help="only 2019 is accepted (development data)")
    args = parser.parse_args(argv)
    root = project_root()
    out_json, out_md = root / OUT_JSON, root / OUT_MD
    try:
        require_development_year(args.year)
        if args.stage == "readme":
            out_md.write_text(render_md(json.loads(out_json.read_text(encoding="utf-8"))), encoding="utf-8")
            print(f"wrote {out_md}")
            return 0
        if not nhamcs.available(YEAR):
            print(f"NHAMCS files not found under {nhamcs.data_dir()}", file=sys.stderr)
            return 4
        result = run(nhamcs.load_visits(year=YEAR), load_settings(root))
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(_plain(result), indent=2) + "\n", encoding="utf-8")
        out_md.write_text(render_md(json.loads(out_json.read_text(encoding="utf-8"))), encoding="utf-8")
        for key, m in result["thresholds"].items():
            print(f"{key}: base {m['base_rate']:.3f} AUC {m['auc_clamped']['value']:.3f} "
                  f"skill(clamped) {m['brier_skill_clamped']['value']:.4f}")
        print(f"warning rate {result['long_wait_warning']['warning_rate']['value']:.3f}")
        return 0
    except Refused as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return refusal.code


if __name__ == "__main__":
    sys.exit(main())
