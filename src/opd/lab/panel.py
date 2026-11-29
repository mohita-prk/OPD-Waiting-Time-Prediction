"""ONE outputs panel for every tab of the hospital interface: a scored frame in, one JSON-ready dict out.

Predicted = ``estimate`` (the headline number a patient sees); ``mae_p50`` also reports the median (p50) alone. Errors
are predicted minus actual (negative = the patient was told too short). "Sure / Unsure / Wrong" is judged AFTER the fact
from how close the estimate came; it is not a confidence score. A frame must come from ONE source: real and synthetic
rows are never mixed.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from opd.lab.config import load_lab_config

PANEL_KEYS = ("source", "label", "n", "regression", "classification", "sure_unsure_wrong", "worst_misses", "charts",
              "table", "coverage", "latency", "drift", "champion", "run")
CLASSES = ("Low", "Moderate", "High")
REQUIRED = ("date", "actual", "estimate", "wing", "department", "patients_ahead")
N_TOO_SMALL = "n too small: at least 2 rows are needed for these metrics"
SURE_NOTE = "Judged after the fact from how close the prediction came. This is NOT a confidence score."
EVIDENCE_NOTE = ("Evidence strength counts earlier rows of the same wing and department in the reference history; "
                 "with no reference history every row counts as weak.")
TABLE_COLUMNS = ("record_id", "date", "wing", "department", "patients_ahead", "doctors_on_duty", "actual", "p10", "p50",
                 "p90", "estimate", "error", "band")


# ------------------------------------------------------------------------------------------------- run id
def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def run_id(params: dict, seed: int | None, model_version: str, data_hash: str) -> str:
    """First 12 hex characters of the SHA-256 of the canonical JSON of the four inputs: the same run always has the same id."""
    payload = {"params": params, "seed": seed, "model_version": model_version, "data_hash": data_hash}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()[:12]


def frame_hash(frame: pd.DataFrame) -> str:
    """SHA-256 (hex, 16 characters) of the frame's CSV text: the fingerprint of the data a run used."""
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()[:16]


def with_run(panel: dict, params: dict, seed: int | None, model_version: str, data_hash: str) -> dict:
    panel["run"] = {"run_id": run_id(params, seed, model_version, data_hash), "params": params, "seed": seed,
                    "model_version": model_version, "data_hash": data_hash}
    return panel


# -------------------------------------------------------------------------------------------------- helpers
def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def _py(value: object) -> object:
    """A table cell as a plain JSON value (numpy numbers to Python, NaN to None, floats to 2 decimals)."""
    if value is None or (isinstance(value, float | np.floating) and not np.isfinite(value)):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return round(float(value), 2)
    return value


def _class_of(values: np.ndarray, cfg: dict) -> np.ndarray:
    """0 = Low (< low_max), 1 = Moderate, 2 = High (>= high_min)."""
    return np.where(values < cfg["classes"]["low_max"], 0, np.where(values >= cfg["classes"]["high_min"], 2, 1))


def _band(abs_error: np.ndarray, cfg: dict) -> np.ndarray:
    """0 = Sure (<= sure_max), 1 = Unsure (<= unsure_max), 2 = Wrong. A tiny tolerance keeps exact boundaries exact."""
    eps = 1e-9
    return np.where(abs_error <= cfg["sure_max"] + eps, 0, np.where(abs_error <= cfg["unsure_max"] + eps, 1, 2))


def _check_source(frame: pd.DataFrame, source: str, reference: pd.DataFrame | None) -> None:
    for name, part in (("frame", frame), ("reference", reference)):
        if part is None or "source" not in part.columns:
            continue
        found = set(part["source"].dropna().unique())
        if len(found) > 1:
            raise ValueError(f"the {name} mixes sources {sorted(found)}; real and synthetic rows are never mixed")
        if found and found != {source}:
            raise ValueError(f"the {name} has source {sorted(found)[0]!r} but this panel is for {source!r}; "
                             f"real and synthetic rows are never mixed")


# ------------------------------------------------------------------------------------------------- sections
def _regression(actual: np.ndarray, estimate: np.ndarray, p50: np.ndarray | None) -> dict:
    n = len(actual)
    keys = ("mae", "median_abs_error", "rmse", "r2", "bias", "within_5", "within_10", "mae_p50")
    if n < 2:
        return {"n": n, **dict.fromkeys(keys), "note": N_TOO_SMALL}
    error = estimate - actual
    abs_error = np.abs(error)
    total = float(np.sum((actual - actual.mean()) ** 2))
    return {"n": n,
            "mae": float(abs_error.mean()), "median_abs_error": float(np.median(abs_error)),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "r2": None if total == 0 else float(1 - np.sum(error**2) / total),
            "bias": float(error.mean()),
            "within_5": float(np.mean(abs_error <= 5 + 1e-9)), "within_10": float(np.mean(abs_error <= 10 + 1e-9)),
            "mae_p50": None if p50 is None else float(np.abs(p50 - actual).mean()),
            "note": None}


def _binary(positive_actual: np.ndarray, positive_predicted: np.ndarray, threshold: float, direction: str) -> dict:
    tp = int(np.sum(positive_actual & positive_predicted))
    fp = int(np.sum(~positive_actual & positive_predicted))
    fn = int(np.sum(positive_actual & ~positive_predicted))
    tn = int(np.sum(~positive_actual & ~positive_predicted))
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": _f1(precision, recall), "threshold_min": threshold, "direction": direction}


def _classification(actual: np.ndarray, estimate: np.ndarray, cfg: dict) -> dict:
    a, p = _class_of(actual, cfg), _class_of(estimate, cfg)
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (a, p), 1)
    per_class = []
    for i, name in enumerate(CLASSES):
        precision, recall = _ratio(matrix[i, i], matrix[:, i].sum()), _ratio(matrix[i, i], matrix[i, :].sum())
        per_class.append({"class": name, "precision": precision, "recall": recall, "f1": _f1(precision, recall),
                          "support": int(matrix[i, :].sum()), "predicted": int(matrix[:, i].sum())})

    def macro(key: str) -> float | None:
        defined = [row[key] for row in per_class if row[key] is not None]
        return float(np.mean(defined)) if defined else None

    low, high = cfg["classes"]["low_max"], cfg["classes"]["high_min"]
    return {
        "classes": list(CLASSES),
        "class_rules": {"Low": f"< {low:g} min", "Moderate": f"{low:g} to < {high:g} min", "High": f">= {high:g} min"},
        "confusion_matrix": matrix.tolist(), "matrix_note": "Rows are the actual class, columns the predicted class.",
        "per_class": per_class,
        "macro_precision": macro("precision"), "macro_recall": macro("recall"), "macro_f1": macro("f1"),
        "macro_note": "Macro averages use only the classes where the value is defined.",
        "accuracy": _ratio(int(np.trace(matrix)), len(actual)),
        "busy": _binary(actual >= cfg["busy_min"], estimate >= cfg["busy_min"], cfg["busy_min"], "at_least"),
        "quick": _binary(actual <= cfg["quick_max"], estimate <= cfg["quick_max"], cfg["quick_max"], "at_most"),
    }


def _band_counts(bands: np.ndarray) -> dict:
    n = len(bands)
    counts = [int(np.sum(bands == i)) for i in range(3)]
    return {"n": n, "sure": counts[0], "unsure": counts[1], "wrong": counts[2],
            "sure_share": _ratio(counts[0], n), "unsure_share": _ratio(counts[1], n), "wrong_share": _ratio(counts[2], n)}


def _earlier_counts(dates: pd.Series, groups: pd.Series, known: pd.DataFrame) -> np.ndarray:
    """For each row: how many rows of ``known`` (columns date, grp) of the same group are dated strictly before its date."""
    out = np.zeros(len(dates), dtype=int)
    stamps = dates.to_numpy(dtype="datetime64[ns]")
    for group, rows in known.groupby("grp"):
        sorted_dates = np.sort(rows["date"].to_numpy(dtype="datetime64[ns]"))
        mask = (groups == group).to_numpy()
        out[mask] = np.searchsorted(sorted_dates, stamps[mask], side="left")
    return out


def _sure_unsure_wrong(frame: pd.DataFrame, actual: np.ndarray, bands: np.ndarray, reference: pd.DataFrame | None,
                       cfg: dict) -> dict:
    dates = pd.to_datetime(frame["date"])
    wings = frame["wing"].reset_index(drop=True)
    frame_known = pd.DataFrame({"date": dates.to_numpy(), "grp": wings.to_numpy()})
    ref_known = pd.DataFrame(columns=["date", "grp"])
    ref_evidence = pd.DataFrame(columns=["date", "wing", "department"])
    if reference is not None and len(reference):
        keep = np.ones(len(reference), dtype=bool)
        if "record_id" in reference.columns and "record_id" in frame.columns:
            keep = ~reference["record_id"].isin(set(frame["record_id"])).to_numpy()   # a row in both counts once
        ref_dates = pd.to_datetime(reference["date"])
        ref_known = pd.DataFrame({"date": ref_dates.to_numpy()[keep], "grp": reference["wing"].to_numpy()[keep]})
        ref_evidence = pd.DataFrame({"date": ref_dates.to_numpy(), "wing": reference["wing"].to_numpy(),
                                     "department": reference["department"].to_numpy()})

    known_n = (_earlier_counts(dates.reset_index(drop=True), wings, frame_known)
               + _earlier_counts(dates.reset_index(drop=True), wings, ref_known))
    is_new = known_n < cfg["history"]["known_min_outcomes"]

    first = dates.min() if len(dates) else pd.NaT
    before = ref_evidence[ref_evidence["date"] < first] if len(dates) else ref_evidence.iloc[0:0]
    counts = before.groupby(["wing", "department"]).size()
    evidence_n = np.array([int(counts.get((w, d), 0)) for w, d in zip(frame["wing"], frame["department"], strict=True)],
                          dtype=int)
    strength = np.where(evidence_n >= cfg["evidence"]["strong_min"], "strong",
                        np.where(evidence_n >= cfg["evidence"]["medium_min"], "medium", "weak"))
    level = _class_of(actual, cfg)
    return {
        "note": SURE_NOTE,
        "rules": {"sure": f"error <= {cfg['sure_max']:g} min", "unsure": f"error <= {cfg['unsure_max']:g} min",
                  "wrong": f"error > {cfg['unsure_max']:g} min"},
        "overall": _band_counts(bands),
        "by_history_segment": {"known_wing": _band_counts(bands[~is_new]), "new_wing": _band_counts(bands[is_new]),
                               "rule": f"a wing is new for a row when fewer than {cfg['history']['known_min_outcomes']} "
                                       f"rows of it are known before that row's date"},
        "by_actual_level": {name: _band_counts(bands[level == i]) for i, name in enumerate(CLASSES)},
        "by_evidence_strength": {name: _band_counts(bands[strength == name]) for name in ("strong", "medium", "weak")},
        "evidence_note": EVIDENCE_NOTE,
    }


def _table(frame: pd.DataFrame, error: np.ndarray, bands: np.ndarray, limit: int) -> tuple[dict, pd.DataFrame]:
    names = ("sure", "unsure", "wrong")
    view = frame.copy()
    if "record_id" not in view.columns:
        view["record_id"] = [f"row{i + 1}" for i in range(len(view))]
    view["error"] = error
    view["band"] = [names[b] for b in bands]
    columns = [c for c in TABLE_COLUMNS if c in view.columns]
    shown = view[columns].iloc[:limit]
    rows = [[_py(v) for v in row] for row in shown.itertuples(index=False, name=None)]
    return {"columns": columns, "rows": rows, "truncated": len(view) > limit, "total_rows": int(len(view))}, shown


def table_csv(panel: dict) -> str:
    """The panel table as CSV text."""
    table = panel["table"]
    return pd.DataFrame(table["rows"], columns=table["columns"]).to_csv(index=False)


def build_panel(frame: pd.DataFrame, *, source: str, label: str, reference: pd.DataFrame | None = None,
                cfg: dict | None = None) -> dict:
    """The panel of one scored frame (see the module docstring). ``latency``, ``drift``, ``champion`` and ``run`` are None:
    the caller fills what it has. Raises ``ValueError`` for a missing column, a NaN actual or estimate, or mixed sources."""
    cfg = cfg or load_lab_config()
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"the frame is missing column(s): {', '.join(missing)}")
    _check_source(frame, source, reference)
    frame = frame.reset_index(drop=True)
    actual, estimate = frame["actual"].to_numpy(dtype=float), frame["estimate"].to_numpy(dtype=float)
    if np.isnan(actual).any() or np.isnan(estimate).any():
        raise ValueError("actual and estimate must not contain missing values")
    p50 = frame["p50"].to_numpy(dtype=float) if "p50" in frame.columns else None
    error = estimate - actual
    abs_error = np.abs(error)
    bands = _band(abs_error, cfg)
    limits = cfg["limits"]

    coverage = None
    if {"p10", "p90"} <= set(frame.columns) and len(frame):
        low, high = frame["p10"].to_numpy(dtype=float), frame["p90"].to_numpy(dtype=float)
        coverage = {"nominal": 0.8, "coverage_80": float(np.mean((actual >= low) & (actual <= high))),
                    "mean_width_min": float(np.mean(high - low)), "n": int(len(frame))}

    order = np.argsort(-abs_error, kind="stable")[:limits["worst_n"]]
    ids = frame["record_id"] if "record_id" in frame.columns else pd.Series([f"row{i + 1}" for i in range(len(frame))])
    worst = [{"record_id": _py(ids.iloc[i]), "date": _py(frame["date"].iloc[i]), "wing": _py(frame["wing"].iloc[i]),
              "department": _py(frame["department"].iloc[i]), "patients_ahead": _py(frame["patients_ahead"].iloc[i]),
              "actual": _py(actual[i]), "estimate": _py(estimate[i]), "error": _py(error[i])} for i in order]

    daily = (pd.DataFrame({"date": frame["date"].astype(str), "actual": actual, "predicted": estimate})
             .groupby("date", sort=True).agg(actual=("actual", "mean"), predicted=("predicted", "mean"),
                                             n=("actual", "size")).reset_index())
    n = len(frame)
    pick = np.unique(np.linspace(0, n - 1, limits["scatter_max"]).round().astype(int)) if n > limits["scatter_max"] \
        else np.arange(n)
    scatter = [{"actual": _py(actual[i]), "estimate": _py(estimate[i]), "wing": frame["wing"].iloc[i]} for i in pick]
    table, _ = _table(frame, error, bands, limits["table_max"])

    return {
        "source": source, "label": label, "n": n,
        "regression": _regression(actual, estimate, p50),
        "classification": _classification(actual, estimate, cfg),
        "sure_unsure_wrong": _sure_unsure_wrong(frame, actual, bands, reference, cfg),
        "worst_misses": worst,
        "charts": {"daily": [{"date": r.date, "actual": _py(r.actual), "predicted": _py(r.predicted), "n": int(r.n)}
                             for r in daily.itertuples()],
                   "scatter": scatter, "scatter_total": n},
        "table": table,
        "coverage": coverage,
        "latency": None, "drift": None, "champion": None, "run": None,
    }
