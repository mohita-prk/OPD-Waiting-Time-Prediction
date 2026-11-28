"""V4 calibration check on REAL development data: three calibrations of the same raw quantiles, side by side.

    python -m opd.cli.v4_calibration_check                  # Amendment V4-1 run: writes results/v4/calibration_check_v2.json and README_v2.md
    python -m opd.cli.v4_calibration_check --stage readme   # re-renders README_v2.md from the V2 JSON only
    python -m opd.cli.v4_calibration_check --version v1     # the original check; never overwrites the existing V1 files (exit 5)

The V2 run needs Amendment V4-1 recorded in the ledger first (exit 6 otherwise). It adds to V1 (arms (a)-(c), kept as
``holdout_design``): (d) hospital-grouped cross-conformal calibration (inner 5-fold GroupKFold over ALL training hospitals,
out-of-fold raw predictions as scores, model refit on all training hospitals for the test fold), the S2-diag (20
calibration-hospital draws plus a random visit-split control arm), a per-arm verdict against section 7.4 with all three criteria.

DEVELOPMENT DATA ONLY: CDC NHAMCS 2019 (US emergency departments) through ``opd.data.nhamcs.load_visits()``. Any other
year is refused before a file is opened (2020-2022 are sealed final-test data), and ``synth_v2`` is not used here.
This is not an Indian outpatient clinic and not any specific hospital. Docs: ``docs/EVALUATION_PROTOCOL_V4.md`` (4.3, 5, 7.4).

Design (no tuning: every value comes from ``config/v4/*.yaml`` or, for the raw quantile model, ``config/nhamcs_native.yaml``):

- 5-fold GroupKFold by hospital. Inside each training set 25% of the training hospitals (stratified by region, seed
  20261128) are held back for calibration: ``nhamcs_native.split_hospitals``.
- The raw base is the one of ``nhamcs_native``'s ``hybrid_raw``: ridge on log(y + 1) plus boosted quantile residual heads.
- On the pooled out-of-fold predictions three calibrations of the SAME raw quantiles are compared:
  (a) V3 additive CQR (``ConformalCQR``, i.e. ``hybrid_cqr``), (b) pooled ``LogCQR``, (c) ``MondrianCQR`` by triage level.
- ACI replay: the visits of each test hospital are replayed in a fixed seeded order with the serving window (300) and
  the bounded ACI of (b) and (c); (a) is replayed with the unbounded V3 update to show how often it would leave the bounds.

Exit codes: 0 ran; 2 refused (a year other than 2019); 4 the CDC 2019 files are not on this machine; 5 would overwrite V1 files;
6 Amendment V4-1 is not in the ledger.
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
import yaml
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from opd.calibration.conformal import ConformalCQR, aci_update
from opd.calibration.mondrian import (
    POOLED_GROUP,
    LogCQR,
    MondrianCQR,
    bounded_aci_update,
    triage_group,
    v4_calibration_config,
)
from opd.cli import nhamcs_native as nn
from opd.config import project_root
from opd.data import nhamcs

TARGET = nhamcs.TARGET
YEAR = nhamcs.BASE_YEAR
LABEL = "REAL DATA: US emergency departments, CDC NHAMCS 2019, development data (not an Indian outpatient clinic, not any specific hospital)"
METHODS = ("raw", "additive_cqr", "pooled_log_cqr", "mondrian_log_cqr")
NAMES = {"raw": "raw quantiles (no calibration, reference)",
         "additive_cqr": "(a) V3 additive CQR (hybrid_cqr)",
         "pooled_log_cqr": "(b) pooled LogCQR",
         "mondrian_log_cqr": "(c) MondrianCQR by triage"}
SHORT = {"raw": "raw", "additive_cqr": "(a) additive", "pooled_log_cqr": "(b) pooled log", "mondrian_log_cqr": "(c) Mondrian"}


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


def _yaml(root: Path, rel: str) -> dict:
    return yaml.safe_load((root / rel).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_settings(root: Path | None = None) -> dict:
    """Every constant of the check, read from the registered config files (nothing is set in code)."""
    root = root or project_root()
    ev, cal, native = _yaml(root, "config/v4/evaluation.yaml"), v4_calibration_config(root), _yaml(root, "config/nhamcs_native.yaml")
    return {"evaluation": ev["nhamcs"], "endpoints": ev["endpoints"], "acceptance": ev["acceptance"], "calibration": cal,
            "design": ev["calibration"],
            "native": {k: native[k] for k in ("features", "models", "seed")},
            "sources": {rel: sha256_file(root / rel) for rel in
                        ("config/v4/evaluation.yaml", "config/v4/calibration.yaml", "config/nhamcs_native.yaml",
                         "src/opd/calibration/mondrian.py", "src/opd/cli/v4_calibration_check.py")}}


# --------------------------------------------------------------------------------------------------- raw quantile base
def triage_keys(frame: pd.DataFrame) -> np.ndarray:
    return np.array([triage_group(v) for v in frame["triage"].to_numpy()], dtype=object)


def fit_quantile_model(fit_rows: pd.DataFrame, settings: dict):
    """Fit the raw base (ridge on log(y + 1) plus boosted quantile residual heads) on ``fit_rows``; returns a function
    frame -> (n, 3) array of raw p10/p50/p90 in minutes. Same model as ``nhamcs_native``'s ``hybrid_raw``."""
    native = {"features": settings["native"]["features"], "models": settings["native"]["models"],
              "seed": settings["native"]["seed"]}
    qs = native["models"]["quantiles"]
    y_fit = fit_rows[TARGET].to_numpy(float)
    x_fit = nn.make_features(fit_rows)
    base = nn.make_pipeline(native, Ridge(alpha=native["models"]["ridge_alpha"])).fit(x_fit, np.log1p(y_fit))

    def base_minutes(x):
        return np.clip(np.expm1(base.predict(x)), 0, None)

    residual = y_fit - base_minutes(x_fit)
    heads = [nn.make_pipeline(native, nn._hgb(native, loss="quantile", quantile=q)).fit(x_fit, residual) for q in qs]

    def quantiles(frame: pd.DataFrame) -> np.ndarray:
        x = nn.make_features(frame)
        b = base_minutes(x)
        return np.sort(np.clip(np.column_stack([b + h.predict(x) for h in heads]), 0, None), axis=1)

    return quantiles


def fit_raw_fold(train: pd.DataFrame, test: pd.DataFrame, settings: dict, seed: int | None = None) -> dict:
    """Raw p10/p50/p90 (minutes) for the held-back calibration hospitals and for the test hospitals of one fold.

    Same model as ``nhamcs_native``'s ``hybrid_raw``: ridge on log(y + 1) (back-transformed) plus boosted quantile heads on
    the residual, fit on the training hospitals that are NOT held back for calibration. ``seed`` chooses which 25% of the
    training hospitals are held back (default: the registered seed); it is varied only by the S2-diag draws.
    """
    seed = settings["evaluation"]["seed"] if seed is None else int(seed)
    y = train[TARGET].to_numpy(float)
    fit_ids, cal_ids = nn.split_hospitals(train, settings["evaluation"]["calibration_hospital_share"], seed)
    if len(cal_ids) < 1 or len(fit_ids) < 1:
        raise ValueError("not enough hospitals to hold back a calibration set")
    fit_mask = train["hospital"].astype("int64").isin(fit_ids).to_numpy()
    model = fit_quantile_model(train[fit_mask], settings)
    cal_rows = train[~fit_mask]
    return {"cal": model(cal_rows), "cal_y": y[~fit_mask], "cal_group": triage_keys(cal_rows),
            "test": model(test), "n_fit_hospitals": int(len(fit_ids)), "n_cal_hospitals": int(len(cal_ids)),
            "n_cal_rows": int((~fit_mask).sum())}


def inner_grouped_folds(hospitals, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner hospital-grouped K-fold (Amendment V4-1 (i)): seeded, and a hospital is never in both parts of a split."""
    hospitals = np.asarray(hospitals)
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(hospitals)), groups=hospitals))


def fit_cross_conformal_fold(train: pd.DataFrame, test: pd.DataFrame, settings: dict) -> dict:
    """Hospital-grouped cross-conformal inputs for one outer fold (Amendment V4-1 (i)).

    An inner K-fold GroupKFold over ALL training hospitals gives, for every training row, a raw prediction from a model that
    never saw that row's hospital (out-of-fold). Those predictions are the calibration scores' inputs. The model applied to
    the test fold is refit on ALL training hospitals. Returns the same keys ``calibrate_fold`` reads.
    """
    n_splits, seed = settings["design"]["inner_n_splits"], settings["design"]["inner_seed"]
    hospitals = train["hospital"].astype("int64").to_numpy()
    oof = np.full((len(train), 3), np.nan)
    inner = inner_grouped_folds(hospitals, n_splits, seed)
    for fit_idx, held_idx in inner:
        oof[held_idx] = fit_quantile_model(train.iloc[fit_idx], settings)(train.iloc[held_idx])
    if np.isnan(oof).any():
        raise RuntimeError("an inner fold left a training row without an out-of-fold prediction")
    full = fit_quantile_model(train, settings)
    return {"cal": oof, "cal_y": train[TARGET].to_numpy(float), "cal_group": triage_keys(train), "test": full(test),
            "n_fit_hospitals": int(len(np.unique(hospitals))), "n_cal_hospitals": int(len(np.unique(hospitals))),
            "n_cal_rows": int(len(train)), "inner_folds": [{"n_fit_rows": int(len(f)), "n_oof_rows": int(len(h)),
                                                             "n_oof_hospitals": int(len(np.unique(hospitals[h])))} for f, h in inner]}


# --------------------------------------------------------------------------------------------------- the calibrations
def calibrate_fold(raw: dict, test: pd.DataFrame, settings: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The three calibrated ranges (plus the uncalibrated one) for one fold's test rows. Fit on the calibration hospitals
    only, with an effectively unlimited window (a static calibration set, as in ``hybrid_cqr``)."""
    return calibrate_arrays(raw, triage_keys(test), settings)


def calibrate_arrays(raw: dict, test_groups, settings: dict) -> dict:
    """``calibrate_fold`` on arrays: ``raw`` holds cal/cal_y/cal_group/test, ``test_groups`` is one triage key per test row."""
    alpha, cal = settings["calibration"]["alpha"], settings["calibration"]
    offset, min_n = cal["log_transform"]["offset"], cal["mondrian"]["min_group_n"]
    big = 10 ** 9
    c_lo, c_hi, y = raw["cal"][:, 0], raw["cal"][:, 2], raw["cal_y"]
    t_lo, t_hi = raw["test"][:, 0], raw["test"][:, 2]
    additive = ConformalCQR(alpha=alpha, window=big).fit(c_lo, c_hi, y)
    a_lo, a_hi = additive.adjust(t_lo, t_hi, minimum=0.0)                  # exactly nhamcs_native's hybrid_cqr
    pooled = LogCQR(alpha, big, offset).fit(c_lo, c_hi, y)
    mondrian = MondrianCQR(alpha, big, offset, min_n).fit(c_lo, c_hi, y, raw["cal_group"])
    p_lo, p_hi = pooled.interval(t_lo, t_hi)
    m_lo, m_hi, paths = mondrian.interval(t_lo, t_hi, test_groups)
    return {"raw": (t_lo, t_hi), "additive_cqr": (a_lo, a_hi), "pooled_log_cqr": (p_lo, p_hi),
            "mondrian_log_cqr": (m_lo, m_hi), "_additive_q_hat": float(additive.q_hat), "_log_q_hat": float(pooled.q_hat),
            "_paths": paths, "_group_n": {g: m.n for g, m in mondrian.groups.items()}}


# -------------------------------------------------------------------------------------------------------- ACI replay
def replay_fold(raw: dict, test: pd.DataFrame, settings: dict, rng: np.random.Generator) -> dict[str, dict]:
    """Replay each test hospital's visits in a fixed seeded order, one visit at a time, with the serving window and ACI.

    Every hospital starts from the fold's calibration scores (shuffled once with the seed, then the newest ``window`` kept)
    and fresh ACI levels. The shown range uses the working level alpha_t; then the real wait is revealed, the miss flag
    updates alpha_t (bounded for (b) and (c); the unbounded V3 update for (a)), and the score joins the window.
    """
    cal_cfg = settings["calibration"]
    alpha, gamma = cal_cfg["alpha"], cal_cfg["aci"]["gamma"]
    lo_b, hi_b = cal_cfg["aci"]["alpha_t_min"], cal_cfg["aci"]["alpha_t_max"]
    window, offset, min_n = cal_cfg["conformal_window"], cal_cfg["log_transform"]["offset"], cal_cfg["mondrian"]["min_group_n"]
    order = rng.permutation(len(raw["cal_y"]))
    c_lo, c_hi, c_y, c_g = raw["cal"][order, 0], raw["cal"][order, 2], raw["cal_y"][order], raw["cal_group"][order]
    base_add = ConformalCQR(alpha, window).fit(c_lo, c_hi, c_y)
    base_pool = LogCQR(alpha, window, offset).fit(c_lo, c_hi, c_y)
    base_mon = MondrianCQR(alpha, window, offset, min_n).fit(c_lo, c_hi, c_y, c_g)

    n = len(test)
    out = {m: {"inside": np.zeros(n, bool), "hit": np.zeros(n, bool), "lo": np.zeros(n), "hi": np.zeros(n),
               "alpha_last": np.zeros(n)} for m in ("additive_cqr", "pooled_log_cqr", "mondrian_log_cqr")}
    out["mondrian_log_cqr"]["group_path"] = np.zeros(n, bool)
    p_lo, p_hi, y_all = raw["test"][:, 0], raw["test"][:, 2], test[TARGET].to_numpy(float)
    groups, hospitals = triage_keys(test), test["hospital"].astype("int64").to_numpy()
    for hospital in np.sort(np.unique(hospitals)):
        visits = rng.permutation(np.flatnonzero(hospitals == hospital))            # the fixed seeded order
        add, pool, mon = copy.deepcopy(base_add), copy.deepcopy(base_pool), copy.deepcopy(base_mon)
        a_alpha = p_alpha = alpha
        m_alpha = {POOLED_GROUP: alpha}
        for i in visits:
            lo, hi, y, g = float(p_lo[i]), float(p_hi[i]), float(y_all[i]), groups[i]
            # (a) additive CQR, unbounded V3 ACI
            q = add.q_hat_at(a_alpha)
            low = max(lo - q, 0.0)
            high = max(hi + q, low)
            miss = not (low <= y <= high)
            new = aci_update(a_alpha, alpha, gamma, miss)
            out["additive_cqr"]["hit"][i] = not (lo_b <= new <= hi_b)
            out["additive_cqr"]["inside"][i], out["additive_cqr"]["lo"][i], out["additive_cqr"]["hi"][i] = not miss, low, high
            a_alpha = new
            out["additive_cqr"]["alpha_last"][i] = a_alpha
            add.update(lo, hi, y)
            # (b) pooled LogCQR, bounded ACI
            low_a, high_a = pool.interval(np.array([lo]), np.array([hi]), p_alpha)
            low, high = float(low_a[0]), float(high_a[0])
            miss = not (low <= y <= high)
            p_alpha, hit = bounded_aci_update(p_alpha, alpha, gamma, miss, alpha_t_min=lo_b, alpha_t_max=hi_b)
            out["pooled_log_cqr"]["inside"][i], out["pooled_log_cqr"]["hit"][i] = not miss, hit
            out["pooled_log_cqr"]["lo"][i], out["pooled_log_cqr"]["hi"][i] = low, high
            out["pooled_log_cqr"]["alpha_last"][i] = p_alpha
            pool.update(lo, hi, y)
            # (c) MondrianCQR by triage, bounded ACI of the level that produced the range (group or pooled)
            low_a, high_a, paths = mon.interval(np.array([lo]), np.array([hi]), g, alpha_groups=m_alpha,
                                                alpha_pooled=m_alpha[POOLED_GROUP])
            low, high, level = float(low_a[0]), float(high_a[0]), (g if paths[0] == "group" else POOLED_GROUP)
            miss = not (low <= y <= high)
            m_alpha[level], hit = bounded_aci_update(m_alpha.get(level, alpha), alpha, gamma, miss,
                                                     alpha_t_min=lo_b, alpha_t_max=hi_b)
            res = out["mondrian_log_cqr"]
            res["inside"][i], res["hit"][i], res["lo"][i], res["hi"][i] = not miss, hit, low, high
            res["alpha_last"][i], res["group_path"][i] = m_alpha[level], paths[0] == "group"
            mon.update(lo, hi, y, g)
    return out


# ------------------------------------------------------------------------------------------------------------ metrics
def interval_score(lo, hi, y, alpha: float) -> np.ndarray:
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0.0) + (2 / alpha) * np.maximum(y - hi, 0.0)


def band_labels(edges) -> list[str]:
    return [f"<= {edges[0][1]}"] + [f"{lo}-{hi}" for lo, hi in edges[1:-1]] + [f"> {edges[-1][0] - 1}"]


def wait_band(y: np.ndarray, edges) -> pd.Series:
    cuts = [-np.inf] + [hi for _, hi in edges[:-1]] + [np.inf]
    return pd.cut(pd.Series(y), bins=cuts, labels=band_labels(edges))


def evaluate_method(lo, hi, y, rows: pd.DataFrame, boot: nn.ClusterBootstrap, settings: dict, ref_width) -> dict:
    ep, alpha = settings["endpoints"], settings["calibration"]["alpha"]
    lo, hi, y = np.asarray(lo, float), np.asarray(hi, float), np.asarray(y, float)
    pred = pd.DataFrame({"lo": lo, "hi": hi})
    inside = ((y >= lo) & (y <= hi)).astype(float)
    cover = boot.mean(inside)
    width, score = hi - lo, interval_score(lo, hi, y, alpha)
    triage = pd.Series(triage_keys(rows))
    slices_triage = nn.coverage_slices(pred, y, triage, ep["insufficient_evidence_n"])
    for s in slices_triage:
        s["group_criterion_applies"] = bool(s["n"] >= ep["group_min_n"])
        s["note"] = "" if s["n"] >= ep["group_min_n"] else f"insufficient evidence (n < {ep['group_min_n']})"
    eligible = [s for s in slices_triage if s["group_criterion_applies"]]
    worst = min(eligible, key=lambda s: s["coverage"]) if eligible else None
    floor_min = settings["acceptance"]["worst_group_coverage_min"]
    spread = nn.hospital_spread(pred, y, rows["hospital"].to_numpy(), ep["hospital_coverage_floor"])
    ratio = width / np.maximum(ref_width, 1e-9)
    return {
        "marginal": {"coverage": cover["mean"], "ci_low": cover["ci_low"], "ci_high": cover["ci_high"],
                     "in_band": bool(ep["coverage_band"][0] <= cover["mean"] <= ep["coverage_band"][1]),
                     "miss_below_rate": float(np.mean(y < lo)), "miss_above_rate": float(np.mean(y > hi))},
        "by_true_wait_band": nn.coverage_slices(pred, y, wait_band(y, ep["wait_bands"]), ep["insufficient_evidence_n"]),
        "by_triage": slices_triage,
        "worst_triage_group": ({"slice": worst["slice"], "n": worst["n"], "coverage": worst["coverage"],
                                "meets": bool(worst["coverage"] >= floor_min)} if worst else None),
        "by_hospital": spread,
        "width": {"mean": float(width.mean()), "median": float(np.median(width)),
                  "mean_ratio_vs_additive": float(width.mean() / np.mean(ref_width)),
                  "median_ratio_vs_additive": float(np.median(width) / np.median(ref_width)),
                  "median_of_row_ratios": float(np.median(ratio))},
        "interval_score": boot.mean(score),
    }


def replay_summary(res: dict, y: np.ndarray, hospitals: np.ndarray, boot: nn.ClusterBootstrap, settings: dict, bounded: bool) -> dict:
    cover = boot.mean(res["inside"].astype(float))
    per_hospital_hits = pd.Series(res["hit"]).groupby(hospitals).sum()
    out = {"bounded": bounded, "n_visits": int(len(y)),
           "coverage": cover["mean"], "coverage_ci_low": cover["ci_low"], "coverage_ci_high": cover["ci_high"],
           "bound_hits": int(res["hit"].sum()), "bound_hits_per_1000_visits": float(1000 * res["hit"].mean()),
           "share_of_hospitals_with_a_hit": float((per_hospital_hits > 0).mean()),
           "alpha_t_min_seen": float(res["alpha_last"].min()), "alpha_t_max_seen": float(res["alpha_last"].max()),
           "mean_width": float(np.mean(res["hi"] - res["lo"]))}
    if "group_path" in res:
        out["share_of_visits_on_group_path"] = float(res["group_path"].mean())
    out["note"] = ("counts the visits on which the UNBOUNDED V3 update would have left [alpha_t_min, alpha_t_max]" if not bounded
                   else "counts the visits on which the update was clipped at a bound")
    return out


# ----------------------------------------------------------------------------------------------------------- the run
def run(frame: pd.DataFrame, settings: dict) -> dict:
    """The whole check on a frame (the real 2019 file, or a tiny fake frame in the tests)."""
    ev = settings["evaluation"]
    frame = frame.reset_index(drop=True)
    folds = GroupKFold(n_splits=ev["n_splits"])
    rng = np.random.default_rng(ev["seed"])
    parts, collected, replays, infos = [], {m: [] for m in METHODS}, {m: [] for m in METHODS[1:]}, []
    for k, (tr, te) in enumerate(folds.split(frame, groups=frame["hospital"].astype("int64")), start=1):
        train, test = frame.iloc[tr], frame.iloc[te].reset_index(drop=True)
        raw = fit_raw_fold(train, test, settings)
        calibrated = calibrate_fold(raw, test, settings)
        for m in METHODS:
            collected[m].append(calibrated[m])
        replay = replay_fold(raw, test, settings, rng)
        for m in METHODS[1:]:
            replays[m].append(replay[m])
        infos.append({"fold": k, "n_train_rows": int(len(train)), "n_test_rows": int(len(test)),
                      "n_test_hospitals": int(test["hospital"].nunique()), "n_fit_hospitals": raw["n_fit_hospitals"],
                      "n_calibration_hospitals": raw["n_cal_hospitals"], "n_calibration_rows": raw["n_cal_rows"],
                      "additive_q_hat_min": calibrated["_additive_q_hat"], "log_q_hat": calibrated["_log_q_hat"],
                      "calibration_rows_by_triage": {g: int((raw["cal_group"] == g).sum()) for g in sorted(set(raw["cal_group"]))},
                      "mondrian_group_path_share_on_test": float(np.mean([p == "group" for p in calibrated["_paths"]]))})
        parts.append(te)
    order = np.concatenate(parts)
    rows = frame.iloc[order].reset_index(drop=True)
    y = rows[TARGET].to_numpy(float)
    lo = {m: np.concatenate([a for a, _ in collected[m]]) for m in METHODS}
    hi = {m: np.concatenate([b for _, b in collected[m]]) for m in METHODS}
    boot = nn.ClusterBootstrap(rows["hospital"].astype("int64").to_numpy(), ev["bootstrap"]["resamples"], ev["bootstrap"]["seed"])
    ref_width = hi["additive_cqr"] - lo["additive_cqr"]
    methods = {m: {"name": NAMES[m], **evaluate_method(lo[m], hi[m], y, rows, boot, settings, ref_width)} for m in METHODS}
    hospitals = rows["hospital"].astype("int64").to_numpy()
    replay = {m: replay_summary({k: np.concatenate([r[k] for r in replays[m]]) for k in replays[m][0]}, y, hospitals, boot,
                                settings, bounded=(m != "additive_cqr")) for m in METHODS[1:]}
    acc = settings["acceptance"]
    mond = methods["mondrian_log_cqr"]
    worst = mond["worst_triage_group"]
    criteria = {
        "worst_triage_group_coverage_min": acc["worst_group_coverage_min"],
        "worst_triage_group": worst,
        "worst_triage_group_meets": bool(worst and worst["meets"]),
        "marginal_band": settings["endpoints"]["coverage_band"],
        "marginal_coverage": mond["marginal"]["coverage"],
        "marginal_in_band": mond["marginal"]["in_band"],
        "share_hospitals_below_floor": mond["by_hospital"]["share_below_floor"],
        "share_hospitals_below_floor_max": acc["share_below_floor_max"],
        "share_hospitals_below_floor_meets": bool(mond["by_hospital"]["share_below_floor"] <= acc["share_below_floor_max"]),
        "width_ratio_vs_additive_mean": mond["width"]["mean_ratio_vs_additive"],
        "note": "The first two criteria are the ones this stage is accepted on; the hospital criterion is reported only: "
                "it is expected to depend mainly on the S4 unit offsets, not on this stage",
    }
    criteria["stage_accepted_on_group_and_marginal"] = bool(criteria["worst_triage_group_meets"] and criteria["marginal_in_band"])
    return {
        "stage": "v4_calibration_check", "label": LABEL, "year": YEAR, "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": {"n_rows": int(len(rows)), "n_hospitals": int(rows["hospital"].nunique()),
                 "development_data_only": True, "sealed_years_read": False, "synth_v2_used": False},
        "settings": {k: settings[k] for k in ("evaluation", "endpoints", "acceptance", "calibration", "design", "native", "sources")},
        "folds": infos, "methods": methods, "aci_replay": replay, "criteria_7_4": criteria,
        "notes": ["Folds: GroupKFold by hospital (it has no randomness); the seed fixes the calibration-hospital split and the bootstrap.",
                  "Calibrations (a)-(c) use a static calibration set with no window limit; the ACI replay uses the serving window.",
                  "(a) reproduces hybrid_cqr (same code path) but on all 2019 hospitals as V4 allows, so its numbers differ from "
                  "results/nhamcs/native/dev_cv.json, which excluded the 39 hospitals of the earlier final test.",
                  "Coverage by true-wait band is conditional on the outcome: it shows where misses sit, it is not a calibration test, "
                  "and no conformal method can guarantee it (Barber et al.).",
                  "Metrics are unweighted (individual waits); no survey weights."],
    }


# ======================================================================================================================
# Amendment V4-1: hospital-grouped cross-conformal arm (d), S2-diag, per-arm verdict against 7.4
# ======================================================================================================================
LABEL_V2 = LABEL
ARMS_V2 = ("additive_cqr", "pooled_log_cqr", "mondrian_log_cqr", "cc_pooled_log_cqr", "cc_mondrian_log_cqr")
CC_ARMS = ("cc_pooled_log_cqr", "cc_mondrian_log_cqr")
NAMES_V2 = {"additive_cqr": "(a) V3 additive CQR, 25% hold-out",
            "pooled_log_cqr": "(b) pooled LogCQR, 25% hold-out",
            "mondrian_log_cqr": "(c) MondrianCQR by triage, 25% hold-out",
            "cc_pooled_log_cqr": "(d) pooled LogCQR, cross-conformal",
            "cc_mondrian_log_cqr": "(d) MondrianCQR by triage, cross-conformal"}
SHORT_V2 = {"additive_cqr": "(a)", "pooled_log_cqr": "(b)", "mondrian_log_cqr": "(c)",
            "cc_pooled_log_cqr": "(d) pooled", "cc_mondrian_log_cqr": "(d) Mondrian"}
# Reading rule of Amendment V4-1 (v). The rule is fixed by the amendment; the numeric cut-offs that turn its words
# ("below 0.80", "near 0.80", "wide spread") into a test are stated here, are DIAGNOSTIC ONLY and decide nothing else.
DIAG_CUTOFFS = {
    "control_below": 0.78,                 # control coverage under this counts as 'below 0.80' (code defect)
    "mean_near_080_at_least": 0.7875,      # a mean over draws at or above the midpoint of 0.775 and 0.80 counts as 'near 0.80'
    "wide_spread_sd_at_least": 0.01,       # SD of per-draw marginal coverage at or above 1 point counts as 'wide'
    "note": "diagnostic only: these cut-offs read the S2-diag; they are not acceptance thresholds and no criterion of 7.4 uses them"}


def verdict_from_numbers(worst: dict | None, marginal: float, share_below: float, median_rows: float | None, settings: dict) -> dict:
    """Section 7.4 against one set of numbers, criterion by criterion. 'MET' only when all three hold."""
    acc, ep = settings["acceptance"], settings["endpoints"]
    c_worst = {"value": worst["coverage"] if worst else None, "slice": worst["slice"] if worst else None,
               "n": worst["n"] if worst else None, "threshold": acc["worst_group_coverage_min"], "rule": ">= threshold (groups with n >= 100)",
               "met": bool(worst and worst["coverage"] >= acc["worst_group_coverage_min"])}
    lo, hi = ep["coverage_band"]
    c_marg = {"value": marginal, "band": [lo, hi], "rule": "within band", "met": bool(lo <= marginal <= hi)}
    c_hosp = {"value": share_below, "threshold": acc["share_below_floor_max"], "floor": ep["hospital_coverage_floor"],
              "median_rows_per_hospital": median_rows, "rule": "<= threshold", "met": bool(share_below <= acc["share_below_floor_max"])}
    failed = sum(not c["met"] for c in (c_worst, c_marg, c_hosp))
    return {"worst_triage_group": c_worst, "marginal_coverage": c_marg, "hospitals_below_floor": c_hosp, "n_criteria": 3,
            "n_failed": failed, "verdict": "MET" if failed == 0 else f"NOT MET ({failed} of 3)",
            "accepted": failed == 0,
            "reading": "'(k of 3)' is the number of the three section 7.4 criteria that failed; MET means all three hold"}


def verdict_for_entry(entry: dict, settings: dict) -> dict:
    return verdict_from_numbers(entry["worst_triage_group"], entry["marginal"]["coverage"], entry["by_hospital"]["share_below_floor"],
                                entry["by_hospital"]["median_rows_per_hospital"], settings)


def v1_verdict(v1: dict | None, fallback_entry: dict, settings: dict) -> dict:
    """The V1 check's verdict against 7.4, from the saved V1 JSON when there is one (else from arm (c) of this run)."""
    if v1 is not None:
        crit = v1["criteria_7_4"]
        out = verdict_from_numbers(crit["worst_triage_group"], crit["marginal_coverage"], crit["share_hospitals_below_floor"],
                                   v1["methods"]["mondrian_log_cqr"]["by_hospital"]["median_rows_per_hospital"], settings)
        out["source"] = "results/v4/calibration_check.json (V1, arm (c) MondrianCQR by triage), read, not rewritten"
    else:
        out = verdict_for_entry(fallback_entry, settings)
        out["source"] = "arm (c) of this run (no V1 file found)"
    return out


def worst_group(lo, hi, y, keys, min_n: int) -> dict | None:
    frame = pd.DataFrame({"key": np.asarray(keys), "inside": (y >= lo) & (y <= hi)})
    rows = [{"slice": str(k), "n": int(len(g)), "coverage": float(g["inside"].mean())}
            for k, g in frame.groupby("key", sort=True) if len(g) >= min_n]
    return min(rows, key=lambda r: r["coverage"]) if rows else None


def _spread(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "min": float(v.min()),
            "max": float(v.max()), "n_draws": int(len(v)), "sd_note": "sample SD (ddof = 1) over draws"}


def _corr(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def control_arm(base_raws: list[dict], settings: dict) -> dict:
    """Control: inside the calibration hospitals split VISITS at random (seed 20261128), calibrate on one half and test on
    the other (both directions). Visits of one hospital are then on both sides, so the data are exchangeable by
    construction: coverage should be about 0.80 when the code is right."""
    rng = np.random.default_rng(settings["design"]["diag_seed_base"])
    per_fold, tot = [], {m: [0, 0] for m in ("additive_cqr", "pooled_log_cqr", "mondrian_log_cqr")}
    for k, raw in enumerate(base_raws, start=1):
        perm = rng.permutation(len(raw["cal_y"]))
        half = len(perm) // 2
        halves = {"first_half_calibrates": (perm[:half], perm[half:]), "second_half_calibrates": (perm[half:], perm[:half])}
        fold = {"fold": k, "n_calibration_hospital_rows": int(len(perm))}
        for name, (cal_i, test_i) in halves.items():
            sub = {"cal": raw["cal"][cal_i], "cal_y": raw["cal_y"][cal_i], "cal_group": raw["cal_group"][cal_i],
                   "test": raw["cal"][test_i]}
            out = calibrate_arrays(sub, raw["cal_group"][test_i], settings)
            y_test = raw["cal_y"][test_i]
            fold[name] = {"n_calibrate": int(len(cal_i)), "n_test": int(len(test_i)), "log_q_hat": out["_log_q_hat"]}
            for m in tot:
                lo, hi = out[m]
                inside = (y_test >= lo) & (y_test <= hi)
                fold[name][f"coverage_{m}"] = float(inside.mean())
                tot[m][0] += int(inside.sum())
                tot[m][1] += int(len(y_test))
        per_fold.append(fold)
    coverage = {m: hit / n for m, (hit, n) in tot.items()}
    cutoff = DIAG_CUTOFFS["control_below"]
    lowest = min(coverage.values())
    return {"design": "random split of the VISITS of the calibration hospitals into two halves (seed "
                      f"{settings['design']['diag_seed_base']}); calibrate on one half, test on the other, both directions",
            "coverage": coverage, "n_test_rows": int(tot["pooled_log_cqr"][1]), "lowest_coverage": float(lowest),
            "cutoff": cutoff, "below_cutoff": bool(lowest < cutoff), "per_fold": per_fold,
            "reading": f"a control coverage below {cutoff} counts as 'below 0.80' (code defect); diagnostic only"}


def reading_rule(control: dict, spread_pooled: dict) -> dict:
    """Amendment V4-1 (v) reading rule applied literally with the diagnostic cut-offs of ``DIAG_CUTOFFS``."""
    c = DIAG_CUTOFFS
    near_080 = spread_pooled["mean"] >= c["mean_near_080_at_least"]
    wide = spread_pooled["sd"] >= c["wide_spread_sd_at_least"]
    if control["below_cutoff"]:
        outcome, meaning = "CONTROL_BELOW_080", "control below 0.80: a code defect"
    elif near_080 and wide:
        outcome, meaning = "MEAN_NEAR_080_WIDE_SPREAD", "mean over draws near 0.80 with wide spread: the 25% design was the cause"
    elif not near_080:
        outcome, meaning = "MEAN_NEAR_0775", "mean over draws staying near 0.775: hospitals are not exchangeable (inherent)"
    else:
        outcome, meaning = "NO_RULE_MATCHED", "mean near 0.80 but a narrow spread: none of the three readings of the rule applies as written"
    return {"outcome": outcome, "meaning": meaning, "cutoffs": c, "applied_to": "pooled LogCQR marginal coverage over draws",
            "control_lowest_coverage": control["lowest_coverage"], "mean": spread_pooled["mean"], "sd": spread_pooled["sd"],
            "mean_near_080": bool(near_080), "wide_spread": bool(wide)}


def run_diag(frame: pd.DataFrame, settings: dict, outer: list, base_raws: list[dict]) -> dict:
    """S2-diag (Amendment V4-1 (v)): outer folds unchanged, ``diag_draws`` calibration-hospital draws (seed base + r) of the
    25% hold-out design, plus the control arm. Draw 0 uses the registered seed and so reproduces the V1 design."""
    design, gmin = settings["design"], settings["endpoints"]["group_min_n"]
    draws, pairs = [], []
    for r in range(design["diag_draws"]):
        seed = design["diag_seed_base"] + r
        lo = {m: [] for m in ("additive_cqr", "pooled_log_cqr", "mondrian_log_cqr")}
        hi = {m: [] for m in lo}
        ys, keys = [], []
        for k, (tr, te) in enumerate(outer, start=1):
            train, test = frame.iloc[tr], frame.iloc[te].reset_index(drop=True)
            raw = base_raws[k - 1] if r == 0 else fit_raw_fold(train, test, settings, seed=seed)
            out = calibrate_fold(raw, test, settings)
            y = test[TARGET].to_numpy(float)
            ys.append(y)
            keys.append(triage_keys(test))
            for m in lo:
                lo[m].append(out[m][0])
                hi[m].append(out[m][1])
            pairs.append({"draw": r, "seed": seed, "fold": k, "log_q_hat": out["_log_q_hat"], "additive_q_hat": out["_additive_q_hat"],
                          "n_calibration_hospitals": raw["n_cal_hospitals"],
                          **{f"coverage_{m}": float(np.mean((y >= out[m][0]) & (y <= out[m][1]))) for m in lo}})
        y_all, k_all = np.concatenate(ys), np.concatenate(keys)
        entry = {"draw": r, "seed": seed}
        for m in lo:
            low, high = np.concatenate(lo[m]), np.concatenate(hi[m])
            entry[f"marginal_{m}"] = float(np.mean((y_all >= low) & (y_all <= high)))
            entry[f"worst_triage_{m}"] = worst_group(low, high, y_all, k_all, gmin)
        draws.append(entry)
        print(f"S2-diag draw {r + 1}/{design['diag_draws']} (seed {seed}) pooled {entry['marginal_pooled_log_cqr']:.4f} "
              f"mondrian {entry['marginal_mondrian_log_cqr']:.4f}", file=sys.stderr, flush=True)
    summary = {}
    for m in ("additive_cqr", "pooled_log_cqr", "mondrian_log_cqr"):
        summary[m] = {"marginal_coverage": _spread([d[f"marginal_{m}"] for d in draws]),
                      "worst_triage_coverage": _spread([d[f"worst_triage_{m}"]["coverage"] for d in draws if d[f"worst_triage_{m}"]])}
    control = control_arm(base_raws, settings)
    by_fold = {k: [p for p in pairs if p["fold"] == k] for k in range(1, len(outer) + 1)}
    return {"purpose": "diagnostic only (Amendment V4-1 (v)): outer folds unchanged; calibration-hospital draws of the 25% "
                       "hold-out design; nothing here is an acceptance measure or is used to choose anything",
            "n_draws": design["diag_draws"], "seeds": [design["diag_seed_base"] + r for r in range(design["diag_draws"])],
            "draws": draws, "summary_over_draws": summary, "per_fold_pairs": pairs,
            "per_fold_log_q_hat_range_over_draws": {str(k): {"min": min(p["log_q_hat"] for p in v), "max": max(p["log_q_hat"] for p in v),
                                                             "mean": float(np.mean([p["log_q_hat"] for p in v]))} for k, v in by_fold.items()},
            "corr_log_q_hat_vs_fold_coverage_pooled": {"all_pairs": _corr([p["log_q_hat"] for p in pairs],
                                                                          [p["coverage_pooled_log_cqr"] for p in pairs]),
                                                       "by_fold_over_draws": {str(k): _corr([p["log_q_hat"] for p in v],
                                                                                            [p["coverage_pooled_log_cqr"] for p in v])
                                                                              for k, v in by_fold.items()}},
            "control": control, "reading_rule": reading_rule(control, summary["pooled_log_cqr"]["marginal_coverage"]),
            "draw0_matches_registered_seed": bool(draws[0]["seed"] == settings["evaluation"]["seed"])}


# -------------------------------------------------------------------------------------------------------- the V2 run
def run_v2(frame: pd.DataFrame, settings: dict, v1_result: dict | None = None) -> dict:
    """Amendment V4-1: 25% hold-out arms (a)-(c) kept as in V1, hospital-grouped cross-conformal arm (d), S2-diag, verdicts."""
    ev, design = settings["evaluation"], settings["design"]
    frame = frame.reset_index(drop=True)
    outer = list(GroupKFold(n_splits=ev["n_splits"]).split(frame, groups=frame["hospital"].astype("int64")))
    rng = np.random.default_rng(ev["seed"])
    hold = {m: [] for m in METHODS}
    cc = {m: [] for m in ("pooled_log_cqr", "mondrian_log_cqr")}
    replays = {m: [] for m in METHODS[1:]}
    hold_infos, cc_infos, base_raws, parts = [], [], [], []
    for k, (tr, te) in enumerate(outer, start=1):
        train, test = frame.iloc[tr], frame.iloc[te].reset_index(drop=True)
        raw = fit_raw_fold(train, test, settings)
        base_raws.append(raw)
        calibrated = calibrate_fold(raw, test, settings)
        for m in METHODS:
            hold[m].append(calibrated[m])
        replay = replay_fold(raw, test, settings, rng)
        for m in METHODS[1:]:
            replays[m].append(replay[m])
        hold_infos.append({"fold": k, "n_train_rows": int(len(train)), "n_test_rows": int(len(test)),
                           "n_test_hospitals": int(test["hospital"].nunique()), "n_fit_hospitals": raw["n_fit_hospitals"],
                           "n_calibration_hospitals": raw["n_cal_hospitals"], "n_calibration_rows": raw["n_cal_rows"],
                           "additive_q_hat": calibrated["_additive_q_hat"], "log_q_hat": calibrated["_log_q_hat"],
                           "calibration_rows_by_triage": {g: int((raw["cal_group"] == g).sum()) for g in sorted(set(raw["cal_group"]))},
                           "mondrian_group_path_share_on_test": float(np.mean([p == "group" for p in calibrated["_paths"]]))})
        ccraw = fit_cross_conformal_fold(train, test, settings)
        ccal = calibrate_fold(ccraw, test, settings)
        for m in cc:
            cc[m].append(ccal[m])
        cc_infos.append({"fold": k, "n_training_hospitals": ccraw["n_cal_hospitals"], "n_oof_calibration_rows": ccraw["n_cal_rows"],
                         "n_test_rows": int(len(test)), "log_q_hat": ccal["_log_q_hat"], "additive_q_hat": ccal["_additive_q_hat"],
                         "inner_folds": ccraw["inner_folds"], "calibration_rows_by_triage":
                             {g: int((ccraw["cal_group"] == g).sum()) for g in sorted(set(ccraw["cal_group"]))},
                         "mondrian_group_path_share_on_test": float(np.mean([p == "group" for p in ccal["_paths"]]))})
        parts.append(te)
        print(f"fold {k}/{ev['n_splits']} done", file=sys.stderr, flush=True)
    order = np.concatenate(parts)
    rows = frame.iloc[order].reset_index(drop=True)
    y = rows[TARGET].to_numpy(float)
    boot = nn.ClusterBootstrap(rows["hospital"].astype("int64").to_numpy(), ev["bootstrap"]["resamples"], ev["bootstrap"]["seed"])
    lo = {m: np.concatenate([a for a, _ in hold[m]]) for m in METHODS}
    hi = {m: np.concatenate([b for _, b in hold[m]]) for m in METHODS}
    for m in cc:
        lo[f"cc_{m}"] = np.concatenate([a for a, _ in cc[m]])
        hi[f"cc_{m}"] = np.concatenate([b for _, b in cc[m]])
    ref_width = hi["additive_cqr"] - lo["additive_cqr"]
    entries = {m: evaluate_method(lo[m], hi[m], y, rows, boot, settings, ref_width) for m in (*METHODS, *CC_ARMS)}
    hold_methods = {m: {"name": NAMES[m], **entries[m]} for m in METHODS}
    cc_methods = {m: {"name": NAMES_V2[m], **entries[m]} for m in CC_ARMS}
    hospitals = rows["hospital"].astype("int64").to_numpy()
    replay = {m: replay_summary({k: np.concatenate([r[k] for r in replays[m]]) for k in replays[m][0]}, y, hospitals, boot,
                                settings, bounded=(m != "additive_cqr")) for m in METHODS[1:]}
    for r in replay.values():
        r["secondary_analysis"] = True
    verdicts = {m: verdict_for_entry(entries[m], settings) for m in ARMS_V2}
    stage_accepted = {"by_arm": {m: bool(v["accepted"]) for m, v in verdicts.items()},
                      "stage_accepted": bool(any(verdicts[m]["accepted"] for m in CC_ARMS)),
                      "rule": "an arm is accepted only when ALL THREE section 7.4 criteria hold (worst triage group, hospitals "
                              "below 0.60, marginal coverage); the stage is accepted when a cross-conformal arm (d) is",
                      "includes_all_three_criteria": True}
    consistency = None
    if v1_result is not None:
        consistency = {m: {"v1_marginal_coverage": v1_result["methods"][m]["marginal"]["coverage"],
                           "v2_marginal_coverage": entries[m]["marginal"]["coverage"],
                           "equal": bool(abs(v1_result["methods"][m]["marginal"]["coverage"] - entries[m]["marginal"]["coverage"]) < 1e-12)}
                       for m in METHODS}
    diag = run_diag(frame, settings, outer, base_raws)
    return {
        "stage": "v4_calibration_check_v2", "amendment": "V4-1", "label": LABEL_V2, "year": YEAR,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": {"n_rows": int(len(rows)), "n_hospitals": int(rows["hospital"].nunique()),
                 "development_data_only": True, "sealed_years_read": False, "synth_v2_used": False},
        "settings": {k: settings[k] for k in ("evaluation", "endpoints", "acceptance", "calibration", "design", "native", "sources")},
        "holdout_design": {"description": "V1 design: 25% of the training hospitals (stratified by region, seed 20261128) are held "
                                          "back and calibrate; the raw model is fit on the other 75%",
                           "folds": hold_infos, "methods": hold_methods},
        "cross_conformal": {"description": "Amendment V4-1 (i): inner GroupKFold(" f"{design['inner_n_splits']}, shuffle, seed "
                                           f"{design['inner_seed']}) over ALL training hospitals; out-of-fold raw predictions are the "
                                           "calibration scores; the model for the test fold is refit on ALL training hospitals; "
                                           "Mondrian groups and min_group_n are counted on these scores",
                            "folds": cc_infos, "methods": cc_methods},
        "aci_replay": {"secondary_analysis": True,
                       "note": "SECONDARY analysis, exactly as in V1 (25% hold-out design); it is NOT the section 7.4 measure "
                               "(Amendment V4-1 (ii))", "methods": replay},
        "verdict_7_4": {"v1_check": v1_verdict(v1_result, entries["mondrian_log_cqr"], settings), "arms": verdicts},
        "stage_accepted": stage_accepted, "s2_diag": diag, "consistency_with_v1": consistency,
        "notes": ["Folds: GroupKFold by hospital; the seed fixes the calibration-hospital split, the inner folds and the bootstrap.",
                  "Hospital-cluster bootstrap intervals are CONDITIONAL ON THE FITTED CALIBRATION DRAW: they resample test hospitals "
                  "only and understate the uncertainty that comes from which hospitals calibrated (Amendment V4-1 (vi)).",
                  "Section 7.4's reference values exclude the 39 V3 final hospitals and are NOT comparable with the 195-hospital "
                  "numbers here (Amendment V4-1 (vi)).",
                  "Coverage by true-wait band is conditional on the outcome: it shows where misses sit, it is not a calibration test, "
                  "and no conformal method can guarantee it (Barber et al.).",
                  "Metrics are unweighted (individual waits); no survey weights."],
    }


# ---------------------------------------------------------------------------------------------------------- README
def _p(v: float) -> str:
    return f"{100 * v:.1f}%"


def render_readme(result: dict) -> str:
    """The README, generated from the JSON dict only."""
    m, rep, crit, data = result["methods"], result["aci_replay"], result["criteria_7_4"], result["data"]
    ep = result["settings"]["endpoints"]
    lines = [
        "# V4 calibration check (S2): additive vs log-scale vs Mondrian ranges", "",
        f"**{result['label']}**", "",
        f"Development data only: NHAMCS {result['year']}, {data['n_rows']} visits with a recorded wait, {data['n_hospitals']} hospitals. "
        "The sealed final-test years (2020-2022) and `synth_v2` are not used here. Nothing in this file describes an Indian outpatient "
        "clinic. Generated from `calibration_check.json` only; nothing was tuned (all values come from `config/v4/*.yaml`).", "",
        "Method: 5-fold grouped cross-validation by hospital; in each training set 25% of the hospitals (stratified by region) are held "
        "back to calibrate; the same raw quantiles (ridge on log(y + 1) plus boosted quantile heads) are then calibrated three ways "
        "and scored on the pooled out-of-fold predictions. Confidence intervals: hospital-cluster bootstrap "
        f"({result['settings']['evaluation']['bootstrap']['resamples']} resamples, seed {result['settings']['evaluation']['bootstrap']['seed']}).", "",
        "## What this can and cannot show", "",
        "- Conformal ranges give coverage of at least 80% on average, and the same inside each pre-defined group (here triage level) "
        "that has enough calibration data, if the data are exchangeable. They are not a guarantee for any single patient.",
        "- Coverage conditional on a long TRUE wait cannot be guaranteed by any distribution-free method (Barber et al.), and the "
        "tables below show it: see the true-wait band table.",
        "- Hospital-level coverage (below) depends on how different hospitals are, which the triage groups do not capture.", "",
        "## Acceptance criteria of protocol 7.4 for (c) MondrianCQR by triage", "",
        "| criterion | value | threshold | met |", "|---|---|---|---|",
    ]
    w = crit["worst_triage_group"]
    lines += [
        f"| worst triage-group coverage (groups with n >= {ep['group_min_n']}) | "
        + (f"{w['coverage']:.3f} (triage {w['slice']}, n = {w['n']})" if w else "n/a") + f" | >= {crit['worst_triage_group_coverage_min']} | "
        f"{'yes' if crit['worst_triage_group_meets'] else 'NO'} |",
        f"| marginal 80% coverage | {crit['marginal_coverage']:.3f} | in {crit['marginal_band']} | {'yes' if crit['marginal_in_band'] else 'NO'} |",
        f"| share of hospitals with coverage below {ep['hospital_coverage_floor']} (reported only) | {_p(crit['share_hospitals_below_floor'])} "
        f"| <= {_p(crit['share_hospitals_below_floor_max'])} | {'yes' if crit['share_hospitals_below_floor_meets'] else 'NO (reported only)'} |",
        f"| mean width ratio vs (a) (reported, no threshold) | {crit['width_ratio_vs_additive_mean']:.2f} | none | n/a |", "",
        f"Stage verdict on the two criteria this stage owns (worst triage group and marginal coverage): "
        f"**{'MET' if crit['stage_accepted_on_group_and_marginal'] else 'NOT MET'}**. {crit['note']}.", "",
        "## Marginal coverage, width and interval score", "",
        "| calibration | coverage [95% CI] | in [0.78, 0.85] | missed below | missed above | mean width min | median width min | "
        "mean width ratio vs (a) | median width ratio vs (a) | interval score (lower is better) [95% CI] |",
        "|---|---|---|---|---|---|---|---|---|---|"]
    for k in METHODS:
        e = m[k]
        mg, wd, sc = e["marginal"], e["width"], e["interval_score"]
        lines.append(f"| {e['name']} | {mg['coverage']:.3f} [{mg['ci_low']:.3f}, {mg['ci_high']:.3f}] | {'yes' if mg['in_band'] else 'no'} | "
                     f"{_p(mg['miss_below_rate'])} | {_p(mg['miss_above_rate'])} | {wd['mean']:.1f} | {wd['median']:.1f} | "
                     f"{wd['mean_ratio_vs_additive']:.2f} | {wd['median_ratio_vs_additive']:.2f} | {sc['mean']:.1f} [{sc['ci_low']:.1f}, {sc['ci_high']:.1f}] |")
    lines += ["", "## Coverage by true-wait band (conditional on the outcome; not a guarantee)", ""]
    bands = [s["slice"] for s in m["additive_cqr"]["by_true_wait_band"]]
    lines += ["| true wait (min) | n | " + " | ".join(SHORT[k] for k in METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    for i, band in enumerate(bands):
        row = m["additive_cqr"]["by_true_wait_band"][i]
        lines.append(f"| {band} | {row['n']} | " + " | ".join(f"{m[k]['by_true_wait_band'][i]['coverage']:.3f}" for k in METHODS) + " |")
    lines += ["", "## Coverage by triage level", "",
              "Groups with n below 100 are labelled insufficient evidence and are not used for the worst-group criterion.", "",
              "| triage | n | " + " | ".join(SHORT[k] for k in METHODS) + " | note |", "|---|---|" + "---|" * len(METHODS) + "---|"]
    for i, row in enumerate(m["additive_cqr"]["by_triage"]):
        lines.append(f"| {row['slice']} | {row['n']} | " + " | ".join(f"{m[k]['by_triage'][i]['coverage']:.3f}" for k in METHODS)
                     + f" | {row['note']} |")
    lines += ["", "## Coverage by hospital", "",
              "| calibration | hospitals | share below floor | min | p10 | median | p90 | max | median rows per hospital |", "|---|---|---|---|---|---|---|---|---|"]
    for k in METHODS:
        h = m[k]["by_hospital"]
        lines.append(f"| {m[k]['name']} | {h['n_hospitals']} | {_p(h['share_below_floor'])} (floor {h['floor']}) | {h['min']:.2f} | {h['p10']:.2f} | "
                     f"{h['median']:.2f} | {h['p90']:.2f} | {h['max']:.2f} | {h['median_rows_per_hospital']:.0f} |")
    lines += ["", "Per-hospital coverage is noisy at this many rows per hospital: read the spread and the share, not single hospitals.", "",
              "## ACI replay (visits of each hospital in a fixed seeded order, serving window 300, alpha_t bounds "
              f"[{result['settings']['calibration']['aci']['alpha_t_min']}, {result['settings']['calibration']['aci']['alpha_t_max']}])", "",
              "| calibration | replayed coverage [95% CI] | bound hits | hits per 1000 visits | hospitals with a hit | alpha_t range seen | mean width min |",
              "|---|---|---|---|---|---|---|"]
    for k in METHODS[1:]:
        r = rep[k]
        lines.append(f"| {NAMES[k]}{'' if r['bounded'] else ' (unbounded V3 update)'} | {r['coverage']:.3f} [{r['coverage_ci_low']:.3f}, "
                     f"{r['coverage_ci_high']:.3f}] | {r['bound_hits']} | {r['bound_hits_per_1000_visits']:.1f} | {_p(r['share_of_hospitals_with_a_hit'])} | "
                     f"{r['alpha_t_min_seen']:.3f} to {r['alpha_t_max_seen']:.3f} | {r['mean_width']:.1f} |")
    long_band = m["additive_cqr"]["by_true_wait_band"][-1]
    lines += ["", "For (a) the count is the number of visits on which the unbounded V3 update would have left the bounds; for (b) and (c) "
              "it is the number of visits on which the bounded update was clipped.", "",
              "## Plain reading of the numbers", ""]
    for k in METHODS[1:]:
        e = m[k]
        lines.append(f"- {NAMES[k]}: coverage {e['marginal']['coverage']:.3f} overall, "
                     f"{e['by_true_wait_band'][-1]['coverage']:.3f} for true waits {long_band['slice']} min (n = {long_band['n']}), "
                     f"{e['by_true_wait_band'][-2]['coverage']:.3f} for {e['by_true_wait_band'][-2]['slice']} min.")
    lines += ["- Coverage conditional on a long TRUE wait cannot be guaranteed: whichever calibration is used, ranges are built from "
              "information known at arrival, and the waits that turn out longest are the ones the model could not foresee. "
              "The numbers above are what was measured, not a promise.", "",
              "## Notes", ""] + [f"- {n}" for n in result["notes"]] + [""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------- CLI
CI_LABEL = "95% CI, hospital-cluster bootstrap, conditional on the fitted calibration draw"


def _met(c: dict) -> str:
    return "MET" if c["met"] else "NOT MET"


def render_readme_v2(result: dict) -> str:
    """README_v2, generated from the V2 JSON dict only (no number is typed by hand)."""
    hold, ccm = result["holdout_design"]["methods"], result["cross_conformal"]["methods"]
    allm = {**{k: hold[k] for k in ("additive_cqr", "pooled_log_cqr", "mondrian_log_cqr")}, **ccm}
    ver, v1, data = result["verdict_7_4"]["arms"], result["verdict_7_4"]["v1_check"], result["data"]
    ep, d, st = result["settings"]["endpoints"], result["s2_diag"], result["stage_accepted"]
    boot = result["settings"]["evaluation"]["bootstrap"]
    lines = [
        "# V4 calibration check, V2 (Amendment V4-1): cross-conformal calibration and S2-diag", "",
        f"**{result['label']}**", "",
        f"Development data only: NHAMCS {result['year']}, {data['n_rows']} visits with a recorded wait, {data['n_hospitals']} hospitals. "
        "The sealed final-test years (2020-2022) and `synth_v2` are not used. Nothing here describes an Indian outpatient clinic. "
        "Generated from `calibration_check_v2.json` only; nothing was tuned (values come from `config/v4/*.yaml`). The V1 files "
        "(`calibration_check.json`, `README.md`) are kept unchanged for comparison.", "",
        f"Every confidence interval in this file is a hospital-cluster bootstrap ({boot['resamples']} resamples, seed {boot['seed']}) "
        "and is **conditional on the fitted calibration draw**: it resamples test hospitals only and understates the uncertainty "
        "that comes from which hospitals calibrated.", "",
        "## Verdict against protocol section 7.4", "",
        f"**V1 check verdict against 7.4: {v1['verdict']}**. "
        f"Numbers (V1, 25% hold-out, (c) MondrianCQR by triage): worst triage-group coverage {v1['worst_triage_group']['value']:.3f} "
        f"(threshold >= {v1['worst_triage_group']['threshold']}, {_met(v1['worst_triage_group'])}); marginal coverage "
        f"{v1['marginal_coverage']['value']:.3f} (band {v1['marginal_coverage']['band']}, {_met(v1['marginal_coverage'])}); share of hospitals below "
        f"{v1['hospitals_below_floor']['floor']} coverage {_p(v1['hospitals_below_floor']['value'])} (threshold <= "
        f"{_p(v1['hospitals_below_floor']['threshold'])}, {_met(v1['hospitals_below_floor'])}). "
        "The V1 stage flag, which left out the hospital criterion, is not used here. That the S4 unit offsets would repair the "
        "hospital criterion is a hypothesis, not a result.", "",
        "Section 7.4's reference values (C1 0.122, B0 0.103; worst triage group 0.653 and 0.785) exclude the 39 V3 final hospitals and "
        "are **not comparable** with the 195-hospital numbers of this check.", "",
        "V2 verdict against 7.4, per arm (criteria: worst triage group >= 0.75 for groups with n >= 100; share of hospitals below 0.60 "
        "<= 0.10; marginal coverage in [0.78, 0.85]). \"NOT MET (k of 3)\" means k of the three criteria failed.", "",
        "| arm | worst triage group | hospitals below 0.60 | marginal coverage | verdict |", "|---|---|---|---|---|"]
    for k in ARMS_V2:
        v = ver[k]
        w = v["worst_triage_group"]
        lines.append(f"| {NAMES_V2[k]} | {w['value']:.3f} (triage {w['slice']}, n = {w['n']}): {_met(w)} | "
                     f"{_p(v['hospitals_below_floor']['value'])}: {_met(v['hospitals_below_floor'])} | "
                     f"{v['marginal_coverage']['value']:.3f}: {_met(v['marginal_coverage'])} | **{v['verdict']}** |")
    lines += ["", "Stage-level accepted flag (all three criteria; a cross-conformal arm (d) must meet them): "
                  f"**{'ACCEPTED' if st['stage_accepted'] else 'NOT ACCEPTED'}**. Per arm: "
                  + ", ".join(f"{SHORT_V2[k]} {'yes' if st['by_arm'][k] else 'no'}" for k in ARMS_V2) + ".", "",
              "## Side by side: marginal coverage, width, interval score", "",
              f"| arm | marginal coverage [{CI_LABEL}] | missed below | missed above | mean width min | mean width ratio vs (a) | "
              f"interval score, lower is better [{CI_LABEL}] |", "|---|---|---|---|---|---|---|"]
    for k in ARMS_V2:
        e = allm[k]
        mg, wd, sc = e["marginal"], e["width"], e["interval_score"]
        lines.append(f"| {NAMES_V2[k]} | {mg['coverage']:.3f} [{mg['ci_low']:.3f}, {mg['ci_high']:.3f}] | {_p(mg['miss_below_rate'])} | "
                     f"{_p(mg['miss_above_rate'])} | {wd['mean']:.1f} | {wd['mean_ratio_vs_additive']:.2f} | "
                     f"{sc['mean']:.1f} [{sc['ci_low']:.1f}, {sc['ci_high']:.1f}] |")
    lines += ["", "Width ratio is the mean width of the arm divided by the mean width of (a), on the same rows. The interval score "
              "(alpha = 0.2) is a proper score: the honest reading is whether width is bought with a lower score, not whether "
              "coverage moved.", "",
              "## Coverage by true-wait band (conditional on the outcome; not a guarantee)", ""]
    bands = allm["additive_cqr"]["by_true_wait_band"]
    lines += ["| true wait (min) | n | " + " | ".join(SHORT_V2[k] for k in ARMS_V2) + " |", "|---|---|" + "---|" * len(ARMS_V2)]
    for i, row in enumerate(bands):
        lines.append(f"| {row['slice']} | {row['n']} | " + " | ".join(f"{allm[k]['by_true_wait_band'][i]['coverage']:.3f}" for k in ARMS_V2) + " |")
    lines += ["", "## Coverage by triage level", "", f"Groups with n below {ep['group_min_n']} are labelled insufficient evidence and do not enter "
              "the worst-group criterion.", "",
              "| triage | n | " + " | ".join(SHORT_V2[k] for k in ARMS_V2) + " | note |", "|---|---|" + "---|" * len(ARMS_V2) + "---|"]
    for i, row in enumerate(allm["additive_cqr"]["by_triage"]):
        lines.append(f"| {row['slice']} | {row['n']} | " + " | ".join(f"{allm[k]['by_triage'][i]['coverage']:.3f}" for k in ARMS_V2)
                     + f" | {row['note']} |")
    lines += ["", "## Hospitals below the 0.60 coverage floor", "",
              "| arm | hospitals | share below floor | min | p10 | median | p90 | max | median rows per hospital |", "|---|---|---|---|---|---|---|---|---|"]
    for k in ARMS_V2:
        h = allm[k]["by_hospital"]
        lines.append(f"| {NAMES_V2[k]} | {h['n_hospitals']} | {_p(h['share_below_floor'])} (floor {h['floor']}) | {h['min']:.2f} | {h['p10']:.2f} | "
                     f"{h['median']:.2f} | {h['p90']:.2f} | {h['max']:.2f} | {h['median_rows_per_hospital']:.0f} |")
    lines += ["", "Per-hospital coverage is noisy at this many rows per hospital: read the spread and the share, not single hospitals.", "",
              "## Calibration inputs per outer fold", "",
              "| fold | 25% hold-out: calibration hospitals | hold-out log margin | cross-conformal: out-of-fold scores | cross-conformal log margin |",
              "|---|---|---|---|---|"]
    for a, b in zip(result["holdout_design"]["folds"], result["cross_conformal"]["folds"], strict=True):
        lines.append(f"| {a['fold']} | {a['n_calibration_hospitals']} hospitals, {a['n_calibration_rows']} rows | {a['log_q_hat']:.3f} | "
                     f"{b['n_oof_calibration_rows']} rows from {b['n_training_hospitals']} hospitals | {b['log_q_hat']:.3f} |")
    sp = d["summary_over_draws"]
    lines += ["", "## S2-diag (Amendment V4-1 (v)): diagnostic only", "",
              f"{d['purpose']}. Outer folds unchanged; {d['n_draws']} calibration-hospital draws of the 25% hold-out design "
              f"(seeds {d['seeds'][0]} to {d['seeds'][-1]}). SD is the sample SD over draws.", "",
              "| quantity | mean | SD | min | max |", "|---|---|---|---|---|"]
    for m, label in (("additive_cqr", "(a) additive"), ("pooled_log_cqr", "(b) pooled"), ("mondrian_log_cqr", "(c) Mondrian")):
        for key, name in (("marginal_coverage", "marginal coverage"), ("worst_triage_coverage", "worst triage-group coverage")):
            s = sp[m][key]
            lines.append(f"| {label}: {name} | {s['mean']:.4f} | {s['sd']:.4f} | {s['min']:.4f} | {s['max']:.4f} |")
    lines += ["", "Per draw:", "", "| draw | seed | (b) marginal | (c) marginal | (b) worst triage | (c) worst triage |", "|---|---|---|---|---|---|"]
    for r in d["draws"]:
        wb, wc = r["worst_triage_pooled_log_cqr"], r["worst_triage_mondrian_log_cqr"]
        lines.append(f"| {r['draw']} | {r['seed']} | {r['marginal_pooled_log_cqr']:.4f} | {r['marginal_mondrian_log_cqr']:.4f} | "
                     f"{wb['coverage']:.3f} (triage {wb['slice']}) | {wc['coverage']:.3f} (triage {wc['slice']}) |")
    lines += ["", "Per outer fold: the log margin of the pooled LogCQR across the draws, and the coverage on that fold's test rows for "
              "draw 0 (the registered seed). Every draw's (log margin, coverage) pair is in the JSON under `s2_diag.per_fold_pairs`.", "",
              "| fold | log margin min | mean | max | draw-0 log margin | draw-0 fold coverage (b) | draw-0 fold coverage (c) |", "|---|---|---|---|---|---|---|"]
    for fold, rg in d["per_fold_log_q_hat_range_over_draws"].items():
        p0 = next(p for p in d["per_fold_pairs"] if p["draw"] == 0 and p["fold"] == int(fold))
        lines.append(f"| {fold} | {rg['min']:.3f} | {rg['mean']:.3f} | {rg['max']:.3f} | {p0['log_q_hat']:.3f} | "
                     f"{p0['coverage_pooled_log_cqr']:.3f} | {p0['coverage_mondrian_log_cqr']:.3f} |")
    corr = d["corr_log_q_hat_vs_fold_coverage_pooled"]["all_pairs"]
    lines += ["", "Correlation of the log margin with the fold coverage over all (draw, fold) pairs: "
              + ("not defined" if corr is None else f"{corr:.2f}") + ".", ""]
    c, rr = d["control"], d["reading_rule"]
    lines += ["### Control arm", "", c["design"] + ". The visits of a hospital are on both sides, so the data are exchangeable by construction.", "",
              "| calibration | coverage on the other half |", "|---|---|"]
    for m, v in c["coverage"].items():
        lines.append(f"| {NAMES.get(m, m)} | {v:.3f} |")
    lines += ["", f"Test rows: {c['n_test_rows']}. Lowest control coverage {c['lowest_coverage']:.3f}; cut-off used {c['cutoff']} "
              "(a coverage below it counts as 'below 0.80'; this cut-off is a diagnostic only and decides nothing else).", "",
              "### Reading rule, applied literally", "",
              "Rule fixed by the amendment: control below 0.80 means a code defect; a mean over draws near 0.80 with wide spread means "
              "the 25% design was the cause; a mean staying near 0.775 means hospitals are not exchangeable (inherent). Diagnostic cut-offs "
              "used to read the words (stated here, not part of the amendment, diagnostic only): "
              f"control < {DIAG_CUTOFFS['control_below']}; mean at or above {DIAG_CUTOFFS['mean_near_080_at_least']} counts as near 0.80, "
              f"below it as near 0.775; SD at or above {DIAG_CUTOFFS['wide_spread_sd_at_least']} counts as wide.", "",
              f"Outcome: **{rr['outcome']}**: {rr['meaning']}. (Applied to the pooled LogCQR marginal coverage: mean {rr['mean']:.4f}, "
              f"SD {rr['sd']:.4f}; control lowest {c['lowest_coverage']:.3f}.)", "",
              "## ACI replay (SECONDARY analysis, not the 7.4 measure)", "",
              result["aci_replay"]["note"] + f". Visits of each hospital in a fixed seeded order, serving window "
              f"{result['settings']['calibration']['conformal_window']}, alpha_t bounds [{result['settings']['calibration']['aci']['alpha_t_min']}, "
              f"{result['settings']['calibration']['aci']['alpha_t_max']}].", "",
              f"| calibration | replayed coverage [{CI_LABEL}] | bound hits | hits per 1000 visits | hospitals with a hit | mean width min |",
              "|---|---|---|---|---|---|"]
    for k, r in result["aci_replay"]["methods"].items():
        lines.append(f"| {NAMES[k]}{'' if r['bounded'] else ' (unbounded V3 update)'} | {r['coverage']:.3f} [{r['coverage_ci_low']:.3f}, "
                     f"{r['coverage_ci_high']:.3f}] | {r['bound_hits']} | {r['bound_hits_per_1000_visits']:.1f} | "
                     f"{_p(r['share_of_hospitals_with_a_hit'])} | {r['mean_width']:.1f} |")
    lines += ["", "## What this can and cannot show", "",
              "- Conformal ranges give coverage of at least 80% on average under exchangeability. Hospitals are not exchangeable, and "
              "with about 39 calibration hospitals per fold the effective calibration sample is closer to the number of hospitals than to the number of visits.",
              "- Coverage conditional on a long TRUE wait cannot be guaranteed by any distribution-free method (Barber et al.); see the true-wait table.",
              "- The honest claim about the log-scale ranges is that they redistribute misses toward fewer long-side misses at about the same "
              "interval score, not that they are better ranges.", "",
              "## Notes", ""] + [f"- {n}" for n in result["notes"]] + [""]
    return "\n".join(lines)


def write_outputs(result: dict, out_dir: Path) -> None:
    """V1 outputs. Refuses to overwrite existing V1 files: they are kept as they are (Amendment V4-1)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "calibration_check.json").exists() or (out_dir / "README.md").exists():
        raise Refused(5, "refused: the V1 files calibration_check.json / README.md already exist and are kept unchanged; "
                         "the V2 outputs are calibration_check_v2.json and README_v2.md")
    nn.write_json(out_dir / "calibration_check.json", result)
    rendered = json.loads((out_dir / "calibration_check.json").read_text(encoding="utf-8"))
    (out_dir / "README.md").write_text(render_readme(rendered), encoding="utf-8")


def write_outputs_v2(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nn.write_json(out_dir / "calibration_check_v2.json", result)
    rendered = json.loads((out_dir / "calibration_check_v2.json").read_text(encoding="utf-8"))
    (out_dir / "README_v2.md").write_text(render_readme_v2(rendered), encoding="utf-8")


def require_amendment_recorded(root: Path) -> str:
    """The V2 run is only allowed after Amendment V4-1 is in the ledger with the hash of the protocol file as it is now."""
    from opd.evaluation import ledger

    current = ledger.file_sha256(root / "docs" / "EVALUATION_PROTOCOL_V4.md")
    for entry in ledger.read(root):
        if (entry.get("event") == "protocol_amended" and "Amendment V4-1" in entry.get("reason", "")
                and entry.get("sha256_of_protocol") == current):
            return current
    raise Refused(6, "refused: Amendment V4-1 is not recorded in the ledger with the current protocol hash; run "
                     "`python -I -m opd.cli.register_v4 --amendment V4-1` first")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=YEAR, help="only 2019 is accepted (development data)")
    parser.add_argument("--out", default="results/v4")
    parser.add_argument("--stage", choices=("run", "readme"), default="run")
    parser.add_argument("--version", choices=("v1", "v2"), default="v2",
                        help="v2 (default): Amendment V4-1, writes calibration_check_v2.json and README_v2.md; v1 never overwrites")
    args = parser.parse_args(argv)
    root = project_root()
    out_dir = root / args.out
    try:
        year = require_development_year(args.year)
        if args.stage == "readme":
            if args.version == "v1":
                if (out_dir / "README.md").exists():
                    raise Refused(5, "refused: README.md (V1) already exists and is kept unchanged")
                result = json.loads((out_dir / "calibration_check.json").read_text(encoding="utf-8"))
                (out_dir / "README.md").write_text(render_readme(result), encoding="utf-8")
            else:
                result = json.loads((out_dir / "calibration_check_v2.json").read_text(encoding="utf-8"))
                (out_dir / "README_v2.md").write_text(render_readme_v2(result), encoding="utf-8")
            return 0
        if args.version == "v2":
            require_amendment_recorded(root)
        elif (out_dir / "calibration_check.json").exists():
            raise Refused(5, "refused: the V1 files already exist and are kept unchanged")
        if not nhamcs.available(year):
            print(f"NHAMCS {year} files not found under {nhamcs.data_dir()}", file=sys.stderr)
            return 4
        frame = nhamcs.load_visits(year=year, stage="development")
        settings = load_settings(root)
        if args.version == "v1":
            result = run(frame, settings)
            write_outputs(result, out_dir)
            return 0
        v1_path = out_dir / "calibration_check.json"
        v1_result = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.exists() else None
        result = run_v2(frame, settings, v1_result)
    except Refused as refusal:
        print(str(refusal), file=sys.stderr)
        return refusal.code
    write_outputs_v2(result, out_dir)
    print(json.dumps({"verdict_7_4": {k: v["verdict"] for k, v in result["verdict_7_4"]["arms"].items()},
                      "v1_check": result["verdict_7_4"]["v1_check"]["verdict"], "stage_accepted": result["stage_accepted"]["stage_accepted"],
                      "s2_diag_reading": result["s2_diag"]["reading_rule"]["outcome"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
