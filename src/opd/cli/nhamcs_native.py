"""Evaluate the approach on REAL data (CDC NHAMCS 2019, US emergency departments) in its native schema.

Protocol: ``docs/NHAMCS_NATIVE_PROTOCOL.md`` (pre-registered, hashed in ``results/nhamcs/native/protocol_hash.json``).
Settings: ``config/nhamcs_native.yaml``. Nothing here describes an Indian outpatient clinic or any specific hospital.

    python -m opd.cli.nhamcs_native --stage dev      # grouped CV on development hospitals only -> dev_cv.json / .md
    python -m opd.cli.nhamcs_native --stage final    # frozen choice on the held-out hospitals, ONCE -> final_test.json / .md
    python -m opd.cli.nhamcs_native --stage readme   # results/nhamcs/native/README.md rendered from the JSON files only

Exit codes: 0 ran; 2 refused because the protocol or the code changed since registration/development, or the
development result is missing; 3 refused because the final hospitals were already read (``--rerun-reason "<why>"``
overrides, is logged, and archives the earlier result); 4 the CDC files are not on this machine.

The project's ``HybridModel`` expects queue features (patients ahead, doctors on duty, ...) that NHAMCS lacks, so a small
native equivalent is written here: linear base + boosted quantile residual heads + split-conformal CQR range
(``opd.calibration.conformal.ConformalCQR`` is reused as is). No sign or monotone constraints: they need those columns.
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from opd.calibration.conformal import ConformalCQR
from opd.config import project_root
from opd.data import nhamcs
from opd.evaluation import significance as sig

TARGET = nhamcs.TARGET
BASELINES = ("global_median", "global_mean", "median_by_triage")
CANDIDATES = ("ridge_log", "hgb_point", "hgb_quantile", "hybrid_cqr")
ALL_NAMES = (*BASELINES, *CANDIDATES, "hybrid_raw")
LABEL = "REAL DATA: US emergency departments, CDC NHAMCS 2019 (not an Indian outpatient clinic, not any specific hospital)"


class Refused(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------------------------- files, hashes, config

def load_cfg(root: Path | None = None, path: str | Path | None = None) -> dict:
    root = root or project_root()
    with Path(path or root / "config" / "nhamcs_native.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(cfg: dict, root: Path) -> dict[str, str]:
    return {rel: sha256_file(root / rel) for rel in cfg["paths"]["frozen_sources"]}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _plain(value):
    """JSON-safe copy (numpy scalars and arrays become Python numbers and lists)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=2) + "\n", encoding="utf-8")


def _ledger(out_dir: Path, event: str, **fields) -> None:
    path = out_dir / "ledger.json"
    entries = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    entries.append({"time_utc": _now(), "event": event, **fields})
    write_json(path, entries)


def check_protocol(cfg: dict, root: Path) -> str:
    """The protocol file must still match the hash registered before any modelling."""
    registered = root / cfg["paths"]["out_dir"] / "protocol_hash.json"
    if not registered.is_file():
        raise Refused(2, f"{registered} is missing: the protocol was not registered")
    current = sha256_file(root / cfg["paths"]["protocol"])
    expected = json.loads(registered.read_text(encoding="utf-8"))["sha256"]
    if current != expected:
        raise Refused(2, "the protocol file changed after registration (hash mismatch); amendments need a new registration")
    return current


# ----------------------------------------------------------------------------------------------------- data handling

def count_long_waits(wait: pd.Series, thresholds, cleaning: dict) -> dict:
    """How many real waits the clinic project's typo rule would have divided; the rule is NOT applied to NHAMCS."""
    wait = pd.Series(wait, dtype=float)
    limit, divisor = float(cleaning["target_typo_threshold"]), float(cleaning["target_typo_divisor"])
    over = wait[wait > limit]
    return {
        "n_valid_waits": int(len(wait)),
        "over": {str(int(t)): int((wait > t).sum()) for t in thresholds},
        "share_over": {str(int(t)): float((wait > t).mean()) if len(wait) else 0.0 for t in thresholds},
        "max_wait_min": float(wait.max()) if len(wait) else 0.0,
        "typo_rule": {"threshold": limit, "divisor": divisor, "would_alter_visits": int(len(over)),
                      "share_of_all_waiting_minutes": float(over.sum() / wait.sum()) if wait.sum() else 0.0,
                      "applied": False,
                      "verdict": "NOT applied: waits above the threshold are real long waits in this survey"},
    }


def split_hospitals(frame: pd.DataFrame, fraction: float, seed: int, stratify: str = "region") -> tuple[np.ndarray, np.ndarray]:
    """(kept, held) hospital ids. ``fraction`` of the hospitals of every stratum is held, chosen with one seeded generator.

    The split is by hospital (never by visit), deterministic for a given frame and seed, and a hospital is in exactly
    one part. A stratum holds ``floor(fraction * size + 0.5)`` hospitals (so a stratum with a single hospital holds none).
    """
    rng = np.random.default_rng(seed)
    held: list[int] = []
    for _, group in frame.groupby(stratify, sort=True):
        ids = np.sort(group["hospital"].astype("int64").unique())
        n_hold = int(np.floor(fraction * len(ids) + 0.5))
        held.extend(rng.permutation(ids)[:n_hold].tolist())
    everyone = np.sort(frame["hospital"].astype("int64").unique())
    held_set = set(held)
    return np.array([h for h in everyone if h not in held_set], dtype="int64"), np.sort(np.array(held, dtype="int64"))


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Native columns only: no invented queue length or staffing, no hospital identity, no survey weight."""
    hour = frame["arrival_hour"].astype(float)
    return pd.DataFrame({
        "age": frame["age"].astype(float), "arrival_hour": hour,
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month": frame["month"].astype(float),
        **{c: frame[c].astype(float) for c in ("region", "metro", "weekday", "sex", "ambulance", "triage", "injury")},
    }, index=frame.index)


def make_pipeline(cfg: dict, estimator) -> Pipeline:
    """Imputer, scaler and encoder live INSIDE the pipeline, so they are fit on training rows only."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=-1.0)),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("num", numeric, list(cfg["features"]["numeric"])),
                              ("cat", categorical, list(cfg["features"]["categorical"]))])
    return Pipeline([("prep", prep), ("model", estimator)])


def _hgb(cfg: dict, *, loss: str, quantile: float | None = None) -> HistGradientBoostingRegressor:
    params = dict(cfg["models"]["hgb"], early_stopping=False, random_state=cfg["seed"], loss=loss)
    if quantile is not None:
        params["quantile"] = quantile
    return HistGradientBoostingRegressor(**params)


# ---------------------------------------------------------------------------------------------------------- models

def _frame(index, estimate, q=None, lo=None, hi=None) -> pd.DataFrame:
    n = len(index)
    cols = {"estimate": np.broadcast_to(np.asarray(estimate, dtype=float), (n,)).copy()}
    for i, name in enumerate(("q10", "q50", "q90")):
        cols[name] = np.full(n, np.nan) if q is None else np.broadcast_to(np.asarray(q, dtype=float)[..., i], (n,)).copy()
    cols["lo"] = np.full(n, np.nan) if lo is None else np.broadcast_to(np.asarray(lo, dtype=float), (n,)).copy()
    cols["hi"] = np.full(n, np.nan) if hi is None else np.broadcast_to(np.asarray(hi, dtype=float), (n,)).copy()
    return pd.DataFrame(cols, index=index)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """Fit every comparator and candidate on ``train`` and predict ``test``. Returns (name -> predictions, info)."""
    qs, seed, alpha = cfg["models"]["quantiles"], cfg["seed"], cfg["calibration"]["alpha"]
    y = train[TARGET].to_numpy(float)
    x_train, x_test = make_features(train), make_features(test)
    out: dict[str, pd.DataFrame] = {}
    idx = test.index

    # baselines
    gq = np.quantile(y, qs)
    out["global_median"] = _frame(idx, gq[1], q=gq, lo=gq[0], hi=gq[2])
    out["global_mean"] = _frame(idx, y.mean())
    by_triage = pd.DataFrame({"key": train["triage"].fillna(-1.0).to_numpy(), "y": y}).groupby("key")["y"]
    table = by_triage.quantile(qs).unstack()
    table.columns = list(range(len(qs)))
    mapped = table.reindex(test["triage"].fillna(-1.0).to_numpy())
    mapped = mapped.fillna(pd.Series(gq, index=table.columns)).to_numpy()   # unseen level -> global quantiles
    out["median_by_triage"] = _frame(idx, mapped[:, 1], q=mapped, lo=mapped[:, 0], hi=mapped[:, 2])

    # ridge on log1p(wait); headline = back-transformed prediction
    ridge = make_pipeline(cfg, Ridge(alpha=cfg["models"]["ridge_alpha"])).fit(x_train, np.log1p(y))
    out["ridge_log"] = _frame(idx, np.clip(np.expm1(ridge.predict(x_test)), 0, None))

    # histogram gradient boosting: point (absolute error) and three quantile heads
    point = make_pipeline(cfg, _hgb(cfg, loss="absolute_error")).fit(x_train, y)
    out["hgb_point"] = _frame(idx, np.clip(point.predict(x_test), 0, None))
    heads = [make_pipeline(cfg, _hgb(cfg, loss="quantile", quantile=q)).fit(x_train, y) for q in qs]
    raw = np.sort(np.clip(np.column_stack([h.predict(x_test) for h in heads]), 0, None), axis=1)
    out["hgb_quantile"] = _frame(idx, raw[:, 1], q=raw, lo=raw[:, 0], hi=raw[:, 2])

    # hybrid: linear base + boosted quantile residual heads + split-conformal CQR range (calibrated on other hospitals)
    fit_ids, cal_ids = split_hospitals(train, cfg["calibration"]["hospital_fraction"], seed)
    if len(cal_ids) < 1 or len(fit_ids) < 1:
        raise ValueError("not enough hospitals to hold back a calibration set")
    fit_mask = train["hospital"].astype("int64").isin(fit_ids).to_numpy()
    x_fit, y_fit = x_train[fit_mask], y[fit_mask]
    base = make_pipeline(cfg, Ridge(alpha=cfg["models"]["ridge_alpha"])).fit(x_fit, np.log1p(y_fit))

    def base_minutes(x):
        return np.clip(np.expm1(base.predict(x)), 0, None)

    residual = y_fit - base_minutes(x_fit)
    res_heads = [make_pipeline(cfg, _hgb(cfg, loss="quantile", quantile=q)).fit(x_fit, residual) for q in qs]

    def hybrid_quantiles(x):
        b = base_minutes(x)
        return np.sort(np.clip(np.column_stack([b + h.predict(x) for h in res_heads]), 0, None), axis=1)

    cal = hybrid_quantiles(x_train[~fit_mask])
    cqr = ConformalCQR(alpha=alpha, window=10 ** 9).fit(cal[:, 0], cal[:, 2], y[~fit_mask])
    hq = hybrid_quantiles(x_test)
    lo, hi = cqr.adjust(hq[:, 0], hq[:, 2], minimum=0.0)
    out["hybrid_cqr"] = _frame(idx, hq[:, 1], q=hq, lo=lo, hi=hi)
    out["hybrid_raw"] = _frame(idx, hq[:, 1], q=hq, lo=hq[:, 0], hi=hq[:, 2])
    info = {"q_hat_min": float(cqr.q_hat), "n_fit_hospitals": int(len(fit_ids)), "n_calibration_hospitals": int(len(cal_ids)),
            "n_calibration_rows": int((~fit_mask).sum())}
    return out, info


# ------------------------------------------------------------------------------------------ statistics (cluster bootstrap)

class ClusterBootstrap:
    """Hospital-block bootstrap: resample whole hospitals with replacement and recompute the visit-weighted mean.

    The resamples are drawn once, so every comparison on the same rows is paired.
    """

    def __init__(self, groups, reps: int, seed: int):
        self.codes, uniques = pd.factorize(np.asarray(groups), sort=True)
        self.n_groups = len(uniques)
        self.counts = np.bincount(self.codes, minlength=self.n_groups).astype(float)
        self.index = np.random.default_rng(seed).integers(0, self.n_groups, size=(reps, self.n_groups))
        self.resampled_counts = self.counts[self.index].sum(axis=1)

    def mean(self, values) -> dict:
        values = np.asarray(values, dtype=float)
        sums = np.bincount(self.codes, weights=values, minlength=self.n_groups)
        means = sums[self.index].sum(axis=1) / self.resampled_counts
        low, high = np.percentile(means, [2.5, 97.5])
        return {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high),
                "n_rows": int(len(values)), "n_hospitals": int(self.n_groups)}


def cluster_bootstrap(values, groups, *, reps: int = 10_000, seed: int = 20261128) -> dict:
    """Mean of ``values`` with a 95% percentile interval from a hospital-block bootstrap."""
    return ClusterBootstrap(groups, reps, seed).mean(values)


def verdict(ci_low: float, ci_high: float, relative_improvement: float, min_improvement: float) -> str:
    """BETTER / WORSE / NO DETECTABLE DIFFERENCE, as in docs/EVALUATION_PROTOCOL.md 2.3 (the project's own function)."""
    return sig.verdict(ci_low, ci_high, relative_improvement, min_improvement)


def compare(est_a, est_b, actual, boot: ClusterBootstrap, min_improvement: float) -> dict:
    actual = np.asarray(actual, dtype=float)
    err_a, err_b = np.abs(np.asarray(est_a, dtype=float) - actual), np.abs(np.asarray(est_b, dtype=float) - actual)
    diff = boot.mean(err_a - err_b)
    mae_a, mae_b = float(err_a.mean()), float(err_b.mean())
    relative = (mae_b - mae_a) / mae_b if mae_b else 0.0
    return {"mae_a": mae_a, "mae_b": mae_b, "delta": diff["mean"], "ci_low": diff["ci_low"], "ci_high": diff["ci_high"],
            "ci_half_width": (diff["ci_high"] - diff["ci_low"]) / 2, "relative_improvement": relative,
            "verdict": verdict(diff["ci_low"], diff["ci_high"], relative, min_improvement)}


def pinball(actual, predicted, tau: float) -> float:
    diff = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))


# ------------------------------------------------------------------------------------------------- scoring one model

def score(pred: pd.DataFrame, y: np.ndarray, boot: ClusterBootstrap, cfg: dict) -> dict:
    ev = cfg["evaluation"]
    error = np.abs(pred["estimate"].to_numpy() - y)
    result: dict = {"n_rows": int(len(y)), "mae": boot.mean(error),
                    "underestimate_rate": float(np.mean(pred["estimate"].to_numpy() < y - ev["underestimate_margin_min"])),
                    "pinball": None, "range": None}
    if pred[["q10", "q50", "q90"]].notna().all().all():
        result["pinball"] = {str(t): pinball(y, pred[c].to_numpy(), t)
                             for t, c in zip(cfg["models"]["quantiles"], ("q10", "q50", "q90"), strict=True)}
    if pred[["lo", "hi"]].notna().all().all():
        lo, hi = pred["lo"].to_numpy(), pred["hi"].to_numpy()
        inside = (y >= lo) & (y <= hi)
        cover = boot.mean(inside.astype(float))
        result["range"] = {"coverage": cover["mean"], "ci_low": cover["ci_low"], "ci_high": cover["ci_high"],
                           "mean_width": float(np.mean(hi - lo)), "median_width": float(np.median(hi - lo)),
                           "miss_below_rate": float(np.mean(y < lo)), "miss_above_rate": float(np.mean(y > hi))}
    return result


def coverage_slices(pred: pd.DataFrame, y: np.ndarray, key: pd.Series, min_rows: int) -> list[dict]:
    lo, hi = pred["lo"].to_numpy(), pred["hi"].to_numpy()
    frame = pd.DataFrame({"key": pd.Series(key).reset_index(drop=True), "inside": (y >= lo) & (y <= hi), "below": y < lo,
                          "above": y > hi, "width": hi - lo})
    rows = []
    for value, group in frame.groupby("key", sort=True, observed=True):
        rows.append({"slice": str(value), "n": int(len(group)), "coverage": float(group["inside"].mean()),
                     "miss_below_rate": float(group["below"].mean()), "miss_above_rate": float(group["above"].mean()),
                     "mean_width": float(group["width"].mean()),
                     "note": "insufficient evidence (n < 30)" if len(group) < min_rows else ""})
    return rows


def hospital_spread(pred: pd.DataFrame, y: np.ndarray, hospitals: np.ndarray, floor: float) -> dict:
    inside = (y >= pred["lo"].to_numpy()) & (y <= pred["hi"].to_numpy())
    per = pd.Series(inside).groupby(np.asarray(hospitals)).agg(["mean", "size"])
    cover = per["mean"].to_numpy()
    q = np.quantile(cover, [0.1, 0.5, 0.9])
    return {"n_hospitals": int(len(per)), "min": float(cover.min()), "p10": float(q[0]), "median": float(q[1]),
            "p90": float(q[2]), "max": float(cover.max()), "share_below_floor": float(np.mean(cover < floor)),
            "floor": floor, "median_rows_per_hospital": float(per["size"].median()),
            "note": "per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals"}


def analyse(preds: dict[str, pd.DataFrame], rows: pd.DataFrame, cfg: dict) -> dict:
    """Scores, comparisons with the baselines (with CIs and verdicts) and calibration diagnostics for the given rows."""
    ev = cfg["evaluation"]
    y = rows[TARGET].to_numpy(float)
    boot = ClusterBootstrap(rows["hospital"].astype("int64").to_numpy(), ev["bootstrap"]["reps"], ev["bootstrap"]["seed"])
    scores = {name: score(preds[name], y, boot, cfg) for name in ALL_NAMES}
    comparisons = {}
    for name in ALL_NAMES:
        comparisons[name] = {}
        for base in (ev["primary_baseline"], ev["secondary_baseline"]):
            if name != base:
                comparisons[name][base] = compare(preds[name]["estimate"], preds[base]["estimate"], y, boot,
                                                  ev["min_mae_improvement"])
    edges = list(ev["wait_bands"])
    labels = [f"<= {edges[0]}"] + [f"{lo + 1}-{hi}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)] + [f"> {edges[-1]}"]
    band = pd.cut(pd.Series(y), bins=[-np.inf, *edges, np.inf], labels=labels)
    keys = {"triage": rows["triage"].map(lambda v: "unknown" if pd.isna(v) else str(int(v))).reset_index(drop=True),
            "region": rows["region"].astype(int).astype(str).reset_index(drop=True),
            "true_wait_band": band}
    calibration = {}
    for name in ALL_NAMES:
        if scores[name]["range"] is None:
            continue
        pred = preds[name].reset_index(drop=True)
        calibration[name] = {"by_" + k: coverage_slices(pred, y, v, ev["min_slice_rows"]) for k, v in keys.items()}
        calibration[name]["by_hospital"] = hospital_spread(pred, y, rows["hospital"].to_numpy(), ev["hospital_coverage_floor"])
    return {"scores": scores, "comparisons": comparisons, "calibration": calibration,
            "calibration_note": "coverage by true-wait band is conditional on the outcome: it shows where misses sit, it is not a calibration test"}


def select_candidate(maes: dict[str, float], order, tie: float) -> str:
    """Lowest pooled MAE; a candidate within ``tie`` minutes of the best goes to the earlier (simpler) one in ``order``."""
    best = min(maes[n] for n in order)
    return next(n for n in order if maes[n] <= best + tie)


# --------------------------------------------------------------------------------------------------------- stages

def _prepare(cfg: dict, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    frame = frame.reset_index(drop=True)
    dev_ids, final_ids = split_hospitals(frame, cfg["split"]["final_fraction"], cfg["seed"], cfg["split"]["stratify"])
    is_final = frame["hospital"].astype("int64").isin(final_ids)
    return frame[~is_final].reset_index(drop=True), frame[is_final].reset_index(drop=True), dev_ids, final_ids


def split_summary(frame: pd.DataFrame, dev: pd.DataFrame, final: pd.DataFrame, dev_ids, final_ids) -> dict:
    def per_region(part):
        return {str(int(r)): int(part.loc[part["region"] == r, "hospital"].nunique()) for r in sorted(frame["region"].unique())}
    return {"unit": "hospital", "n_hospitals_total": int(frame["hospital"].nunique()), "n_dev_hospitals": int(len(dev_ids)),
            "n_final_hospitals": int(len(final_ids)), "n_dev_rows": int(len(dev)), "n_final_rows": int(len(final)),
            "dev_hospitals_by_region": per_region(dev), "final_hospitals_by_region": per_region(final),
            "overlap": int(len(set(dev_ids.tolist()) & set(final_ids.tolist()))),
            "final_hospital_ids_sha256": hashlib.sha256(",".join(map(str, final_ids.tolist())).encode()).hexdigest()}


def run_dev(cfg: dict, frame: pd.DataFrame, root: Path) -> dict:
    """Grouped CV on the development hospitals only. The final hospitals' rows are never read for any score."""
    protocol_hash = check_protocol(cfg, root)
    dev, final, dev_ids, final_ids = _prepare(cfg, frame)
    cleaning = yaml.safe_load((root / "config" / "data.yaml").read_text(encoding="utf-8"))["cleaning"]
    long_waits = count_long_waits(frame[TARGET], cfg["cleaning_rule"]["count_thresholds"], cleaning)
    folds, parts, infos = GroupKFold(n_splits=cfg["cv"]["n_splits"]), [], []
    pooled: dict[str, list[pd.DataFrame]] = {name: [] for name in ALL_NAMES}
    for k, (tr, te) in enumerate(folds.split(dev, groups=dev["hospital"].astype("int64")), start=1):
        train, test = dev.iloc[tr], dev.iloc[te]
        preds, info = fit_predict(train, test, cfg)
        for name in ALL_NAMES:
            pooled[name].append(preds[name])
        y = test[TARGET].to_numpy(float)
        infos.append({"fold": k, "n_train_rows": int(len(train)), "n_test_rows": int(len(test)),
                      "n_test_hospitals": int(test["hospital"].nunique()),
                      "mae": {n: float(np.abs(preds[n]["estimate"].to_numpy() - y).mean()) for n in ALL_NAMES}, **info})
        parts.append(te)
    order = np.concatenate(parts)
    rows = dev.iloc[order]
    preds = {name: pd.concat(pooled[name]).reset_index(drop=True) for name in ALL_NAMES}
    rows = rows.reset_index(drop=True)
    result = analyse(preds, rows, cfg)
    ev = cfg["evaluation"]
    maes = {n: result["scores"][n]["mae"]["mean"] for n in ev["selection_order"]}
    selected = select_candidate(maes, ev["selection_order"], ev["selection_tie_min"])
    result.update({
        "stage": "dev", "label": LABEL, "created_utc": _now(), "protocol_sha256": protocol_hash,
        "source_sha256": source_hashes(cfg, root), "settings": {k: cfg[k] for k in ("seed", "split", "cv", "calibration", "models", "evaluation")},
        "split": split_summary(frame, dev, final, dev_ids, final_ids), "cleaning_rule_check": long_waits, "folds": infos,
        "selection": {"rule": "lowest pooled out-of-fold development MAE among the candidates; ties within "
                             f"{ev['selection_tie_min']} min go to the earlier of {list(ev['selection_order'])}",
                      "mae_by_candidate": maes, "selected": selected,
                      "range_model_fixed_in_advance": ev["range_model"]},
        "unweighted": True, "note": "metrics are unweighted (individual waits); national estimates would need PATWT",
    })
    return result


def run_final(cfg: dict, frame: pd.DataFrame, root: Path, rerun_reason: str | None = None) -> dict:
    """Fit on all development hospitals, score the held-out hospitals ONCE with the frozen choice."""
    out_dir = root / cfg["paths"]["out_dir"]
    final_path = out_dir / "final_test.json"
    if final_path.exists() and not rerun_reason:
        raise Refused(3, f"{final_path} exists: the final hospitals were already read. Use --rerun-reason \"<why>\" to override (logged).")
    protocol_hash = check_protocol(cfg, root)
    dev_path = out_dir / "dev_cv.json"
    if not dev_path.is_file():
        raise Refused(2, "dev_cv.json is missing: run --stage dev first")
    dev_result = json.loads(dev_path.read_text(encoding="utf-8"))
    sources = source_hashes(cfg, root)
    if dev_result["source_sha256"] != sources or dev_result["protocol_sha256"] != protocol_hash:
        raise Refused(2, "code, settings or protocol changed since the development stage was run; re-run dev first")
    selected = dev_result["selection"]["selected"]
    dev, final, dev_ids, final_ids = _prepare(cfg, frame)
    if len(final) == 0:
        raise Refused(2, "no final hospitals found")
    if rerun_reason and final_path.exists():
        n = 1
        while (out_dir / f"final_test.run{n}.json").exists():
            n += 1
        final_path.rename(out_dir / f"final_test.run{n}.json")
    preds, info = fit_predict(dev, final, cfg)
    final = final.reset_index(drop=True)
    preds = {name: frame_.reset_index(drop=True) for name, frame_ in preds.items()}
    result = analyse(preds, final, cfg)
    ev = cfg["evaluation"]
    low, high = ev["coverage_band"]
    range_model = ev["range_model"]
    cover = result["scores"][range_model]["range"]["coverage"]
    s2 = result["comparisons"][selected][ev["primary_baseline"]]
    result.update({
        "stage": "final", "label": LABEL, "created_utc": _now(), "rerun_reason": rerun_reason,
        "protocol_sha256": protocol_hash, "source_sha256": sources, "dev_cv_json_sha256": sha256_file(dev_path),
        "settings": {k: cfg[k] for k in ("seed", "split", "cv", "calibration", "models", "evaluation")},
        "selected_on_development": selected, "fit_info": info,
        "split": split_summary(pd.concat([dev, final]), dev, final, dev_ids, final_ids),
        "success_criteria": {
            "S1_range_calibration": {"model": range_model, "coverage": cover, "band": [low, high],
                                     "passed": bool(low <= cover <= high),
                                     "ci": [result["scores"][range_model]["range"]["ci_low"], result["scores"][range_model]["range"]["ci_high"]]},
            "S2_vs_median_by_triage": {"candidate": selected, "verdict": s2["verdict"], "delta_mae": s2["delta"],
                                       "ci": [s2["ci_low"], s2["ci_high"]], "relative_improvement": s2["relative_improvement"],
                                       "beats_baseline": s2["verdict"] == sig.BETTER},
            "any_candidate_better_than_median_by_triage_descriptive": {
                n: result["comparisons"][n][ev["primary_baseline"]]["verdict"] for n in ev["selection_order"]},
        },
        "unweighted": True, "note": "metrics are unweighted (individual waits); national estimates would need PATWT",
    })
    write_json(final_path, result)
    (out_dir / "final_test.md").write_text(render_md(result), encoding="utf-8")
    _ledger(out_dir, "final_test_run", protocol_sha256=protocol_hash, reason=rerun_reason or "first and only planned run",
            selected=selected)
    return result


# --------------------------------------------------------------------------------------------------------- reports

def _ci(m: dict, nd: int = 1) -> str:
    return f"{m['mean']:.{nd}f} [{m['ci_low']:.{nd}f}, {m['ci_high']:.{nd}f}]"


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _scores_table(result: dict) -> list[str]:
    lines = ["| model | MAE min [95% CI] | pinball 0.1 / 0.5 / 0.9 | under-estimate by 15+ min | 80% range coverage [95% CI] | mean width min |",
             "|---|---|---|---|---|---|"]
    for name in ALL_NAMES:
        s = result["scores"][name]
        pin = " / ".join(f"{s['pinball'][k]:.2f}" for k in ("0.1", "0.5", "0.9")) if s["pinball"] else "n/a"
        rng = s["range"]
        cov = f"{rng['coverage']:.3f} [{rng['ci_low']:.3f}, {rng['ci_high']:.3f}]" if rng else "n/a"
        width = f"{rng['mean_width']:.1f}" if rng else "n/a"
        lines.append(f"| {name} | {_ci(s['mae'], 2)} | {pin} | {_pct(s['underestimate_rate'])} | {cov} | {width} |")
    return lines


def _comparison_table(result: dict, base: str, names=ALL_NAMES) -> list[str]:
    lines = [f"A versus `{base}` (identical rows; negative difference = A better; hospital-block bootstrap):", "",
             "| A | MAE A | MAE baseline | mean difference min [95% CI] | relative gain | verdict | smaller than X min cannot be detected |",
             "|---|---|---|---|---|---|---|"]
    for name in names:
        c = result["comparisons"].get(name, {}).get(base)
        if c:
            lines.append(f"| {name} | {c['mae_a']:.2f} | {c['mae_b']:.2f} | {c['delta']:.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}] | "
                         f"{_pct(c['relative_improvement'])} | **{c['verdict']}** | {c['ci_half_width']:.2f} |")
    return lines


def _slice_table(rows: list[dict], first: str) -> list[str]:
    lines = [f"| {first} | n | coverage | missed below | missed above | mean width min | note |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['slice']} | {r['n']} | {r['coverage']:.3f} | {_pct(r['miss_below_rate'])} | {_pct(r['miss_above_rate'])} | "
                     f"{r['mean_width']:.1f} | {r['note']} |")
    return lines


def _calibration_block(result: dict, name: str) -> list[str]:
    cal = result["calibration"].get(name)
    if not cal:
        return [f"`{name}` has no range."]
    h = cal["by_hospital"]
    lines = [f"#### Range of `{name}`", "",
             f"Across {h['n_hospitals']} hospitals the per-hospital coverage has min {h['min']:.2f}, p10 {h['p10']:.2f}, "
             f"median {h['median']:.2f}, p90 {h['p90']:.2f}, max {h['max']:.2f}; {_pct(h['share_below_floor'])} of hospitals are below "
             f"{h['floor']:.2f} (median {h['median_rows_per_hospital']:.0f} rows per hospital; {h['note']}).", ""]
    for key, first in (("by_triage", "triage level"), ("by_region", "region"), ("by_true_wait_band", "true wait band (min)")):
        lines += [f"By {first}:", "", *_slice_table(cal[key], first), ""]
    return lines


def render_md(result: dict) -> str:
    stage = result["stage"]
    ev = result["settings"]["evaluation"] if "settings" in result else None
    rm = ev["range_model"] if ev else result["success_criteria"]["S1_range_calibration"]["model"]
    sp = result["split"]
    lines = [f"# NHAMCS native-schema evaluation, {'development (grouped CV)' if stage == 'dev' else 'FINAL test (read once)'}", "",
             f"**{LABEL}.** Unweighted metrics (individual waits); national estimates would need the survey weights. "
             "Protocol: `docs/NHAMCS_NATIVE_PROTOCOL.md`.", "",
             f"Protocol SHA-256: `{result['protocol_sha256']}`", "",
             f"Split by hospital: {sp['n_dev_hospitals']} development hospitals ({sp['n_dev_rows']} visits), "
             f"{sp['n_final_hospitals']} final hospitals ({sp['n_final_rows']} visits), overlap {sp['overlap']}.", ""]
    if stage == "dev":
        sel = result["selection"]
        lines += [f"Selected on development only: **{sel['selected']}** ({sel['rule']}).", ""]
    else:
        lines += [f"Frozen choice from development: **{result['selected_on_development']}**. Re-run reason: {result.get('rerun_reason') or 'none (first run)'}.", ""]
    lines += ["## Scores", "", *_scores_table(result), "",
              "Pinball loss for `hybrid_cqr` uses the raw quantile heads; its range is the conformal one.", "",
              "## Comparisons", "", *_comparison_table(result, "median_by_triage"), "", *_comparison_table(result, "global_median"), ""]
    if stage == "final":
        s1, s2 = result["success_criteria"]["S1_range_calibration"], result["success_criteria"]["S2_vs_median_by_triage"]
        lines += ["## Pre-registered success criteria", "",
                  f"- S1 range calibration ({s1['model']}): coverage {s1['coverage']:.3f} (95% CI {s1['ci'][0]:.3f} to {s1['ci'][1]:.3f}) "
                  f"against the band [{s1['band'][0]}, {s1['band'][1]}]: **{'PASS' if s1['passed'] else 'FAIL'}**.",
                  f"- S2 selected candidate `{s2['candidate']}` versus median by triage: **{s2['verdict']}** "
                  f"(difference {s2['delta_mae']:.2f} min, CI {s2['ci'][0]:.2f} to {s2['ci'][1]:.2f}, relative gain {_pct(s2['relative_improvement'])}).", ""]
    lines += ["## Calibration diagnostics", "", result["calibration_note"], ""]
    for name in dict.fromkeys([rm, "hybrid_raw", "hgb_quantile", "median_by_triage"]):
        lines += _calibration_block(result, name)
    if stage == "dev":
        c = result["cleaning_rule_check"]
        lines += ["## Test of an assumption: the clinic project's typo rule", "",
                  f"Of {c['n_valid_waits']} valid waits, {c['over']['200']} exceed 200 min ({_pct(c['share_over']['200'])}) and "
                  f"{c['over']['600']} exceed 600 min ({_pct(c['share_over']['600'])}); the longest is {c['max_wait_min']:.0f} min. "
                  f"The rule (divide waits above {c['typo_rule']['threshold']:.0f} by {c['typo_rule']['divisor']:.0f}) would alter "
                  f"{c['typo_rule']['would_alter_visits']} visits, {_pct(c['typo_rule']['share_of_all_waiting_minutes'])} of all waiting minutes. "
                  f"**{c['typo_rule']['verdict']}.**", ""]
    return "\n".join(lines) + "\n"


def render_readme(out_dir: Path) -> str:
    dev = json.loads((out_dir / "dev_cv.json").read_text(encoding="utf-8"))
    final_path = out_dir / "final_test.json"
    final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.is_file() else None
    reg = json.loads((out_dir / "protocol_hash.json").read_text(encoding="utf-8"))
    c = dev["cleaning_rule_check"]
    lines = ["# NHAMCS native-schema evaluation (REAL DATA)", "",
             f"**{LABEL}.** Nothing here describes an Indian outpatient clinic or any specific hospital. All numbers below are "
             "copied by code from `dev_cv.json` and `final_test.json` in this folder. Metrics are unweighted; national estimates would need the survey weights.", "",
             "## What was done", "",
             "- The protocol `docs/NHAMCS_NATIVE_PROTOCOL.md` was written and hashed before any model was fitted "
             f"(SHA-256 `{reg['sha256']}`, registered {reg['registered_utc']}).",
             f"- Split by hospital, stratified by region, seed {dev['settings']['seed']}: {dev['split']['n_dev_hospitals']} development hospitals "
             f"({dev['split']['n_dev_rows']} visits) and {dev['split']['n_final_hospitals']} final hospitals ({dev['split']['n_final_rows']} visits); "
             f"hospitals present in both parts: {dev['split']['overlap']}.",
             f"- Development: {dev['settings']['cv']['n_splits']}-fold GroupKFold by hospital; selection rule applied to development results only: "
             f"**{dev['selection']['selected']}** was selected.",
             "- The final hospitals were read once by the frozen code" + (f" (re-run reason recorded: {final['rerun_reason']})." if final and final.get("rerun_reason") else "." if final else "; the final stage has NOT been run."),
             "", "## The typo rule does not apply", "",
             f"{c['over']['200']} of {c['n_valid_waits']} real waits exceed 200 min and {c['over']['600']} exceed 600 min (longest {c['max_wait_min']:.0f} min). "
             f"The clinic project's rule would have divided {c['typo_rule']['would_alter_visits']} real long waits by {c['typo_rule']['divisor']:.0f}. It was not applied.", "",
             "## Development results (out-of-fold, development hospitals only)", "", *_scores_table(dev), "",
             *_comparison_table(dev, dev["settings"]["evaluation"]["primary_baseline"], dev["settings"]["evaluation"]["selection_order"]), ""]
    if final:
        s1, s2 = final["success_criteria"]["S1_range_calibration"], final["success_criteria"]["S2_vs_median_by_triage"]
        lines += ["## Final results (held-out hospitals, read once)", "", *_scores_table(final), "",
                  *_comparison_table(final, final["settings"]["evaluation"]["primary_baseline"] if "settings" in final else "median_by_triage"), "",
                  "## Answers to the pre-registered questions", "",
                  f"- Does the 80% range stay calibrated on real skewed waits? Final coverage of `{s1['model']}` is {s1['coverage']:.3f} "
                  f"(95% CI {s1['ci'][0]:.3f} to {s1['ci'][1]:.3f}) against the band [{s1['band'][0]}, {s1['band'][1]}]: **{'PASS' if s1['passed'] else 'FAIL'}**. "
                  f"The nominal level is 0.80.",
                  f"- Does the selected candidate (`{s2['candidate']}`) beat median-by-triage? **{s2['verdict']}** "
                  f"(MAE difference {s2['delta_mae']:.2f} min, CI {s2['ci'][0]:.2f} to {s2['ci'][1]:.2f}, relative gain {_pct(s2['relative_improvement'])}).",
                  "- Descriptive verdicts of every candidate against median-by-triage on the final hospitals: "
                  + "; ".join(f"{n}: {v}" for n, v in final["success_criteria"]["any_candidate_better_than_median_by_triage_descriptive"].items()) + ".", "",
                  "## Where the range fails or holds", ""]
        lines += _calibration_block(final, s1["model"]) + _calibration_block(final, "median_by_triage")
    lines += ["## Limits", "",
              "- NHAMCS is a sample of US hospitals, each seen for one 4-week window; this tests the method on real, skewed data, not any hospital's queue.",
              "- The survey has no queue length or staffing columns, so the clinic model's key inputs do not exist here; the native hybrid drops the constraints that need them.",
              "- Intervals are hospital-block bootstrap intervals with few hospitals; see the CI half-widths in the comparison tables.",
              "- `dev_cv.md` and `final_test.md` hold the full tables, `ledger.json` the run log, `protocol_hash.json` the registered hash.", ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NHAMCS 2019 native-schema evaluation (REAL DATA, US emergency departments)")
    parser.add_argument("--stage", choices=["dev", "final", "readme"], required=True)
    parser.add_argument("--rerun-reason", default=None, help="needed to run the final stage again; logged")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    root = project_root()
    cfg = load_cfg(root, args.config)
    out_dir = root / cfg["paths"]["out_dir"]
    try:
        if args.stage == "readme":
            (out_dir / "README.md").write_text(render_readme(out_dir), encoding="utf-8")
            print(f"wrote {out_dir / 'README.md'}")
            return 0
        if args.stage == "final" and (out_dir / "final_test.json").exists() and not args.rerun_reason:
            raise Refused(3, "final_test.json exists: the final hospitals were already read. Use --rerun-reason \"<why>\" to override (logged).")
        if not nhamcs.available():
            print(f"NHAMCS files not found under {nhamcs.data_dir()}", file=sys.stderr)
            return 4
        frame = nhamcs.load_visits()
        if args.stage == "dev":
            result = run_dev(cfg, frame, root)
            write_json(out_dir / "dev_cv.json", result)
            (out_dir / "dev_cv.md").write_text(render_md(result), encoding="utf-8")
            _ledger(out_dir, "dev_run", protocol_sha256=result["protocol_sha256"], selected=result["selection"]["selected"])
            print(f"selected on development: {result['selection']['selected']}")
        else:
            result = run_final(cfg, frame, root, args.rerun_reason)
            s1 = result["success_criteria"]["S1_range_calibration"]
            print(f"final: coverage {s1['coverage']:.3f}, S1 {'PASS' if s1['passed'] else 'FAIL'}; "
                  f"S2 {result['success_criteria']['S2_vs_median_by_triage']['verdict']}")
        return 0
    except Refused as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        return refusal.code


if __name__ == "__main__":
    sys.exit(main())
