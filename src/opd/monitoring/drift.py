"""Data drift between a reference frame and a current frame.

Method per feature follows Evidently's defaults, chosen by the size of the reference:

* numeric, reference <= 1000 rows: two-sample Kolmogorov-Smirnov test, drift when p <= 0.05.
* numeric, larger reference: Wasserstein distance divided by the reference standard deviation,
  drift when it is >= 0.1.
* categorical (wing, department): chi-squared test on the reference/current counts, drift when
  p <= 0.05.
* fewer than ``min_rows`` (30) non-missing values in either sample: status ``insufficient``; no
  drift is claimed.

The Population Stability Index stays in every numeric report as a secondary number
(``psi``, ``out_of_range``); it does not decide anything. Its 0.10 / 0.25 bands are convention,
not a statistical test, and on a few hundred rows with equal-width bins it is noisy.

The reference should be a labelled period that is NOT the training window (see
``select_reference``); the default months come from ``monitoring.reference_months`` in
``config/data.yaml``.

One test per feature at p <= 0.05 means that, even with no real drift, a check over many
features would flag at least one of them by chance fairly often (roughly 1 - 0.95**k for k
independent features: about one check in three for eight features). The p-values of all the
tests in one report are therefore adjusted together with the Holm-Bonferroni step-down
procedure (``monitoring.multiple_testing: holm``, the default; ``none`` switches it off). Each
feature keeps its raw ``p_value`` and gets a ``p_adjusted``; ``drifted`` uses the adjusted one.
Features judged by the Wasserstein rule (large reference) have no p-value and are not adjusted.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy import stats

P_VALUE_LEVEL = 0.05
WASSERSTEIN_LEVEL = 0.1
KS_MAX_REFERENCE_ROWS = 1000
DEFAULT_CATEGORICAL = ("wing", "department")


def calculate_psi(reference: pd.Series, current: pd.Series, bins: int = 10,
                  epsilon: float = 1e-6) -> dict:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("PSI needs at least one numeric value in both reference and current")

    edges = np.histogram_bin_edges(ref, bins=bins)
    if np.unique(edges).size == 1:
        edges = np.linspace(edges[0] - 0.5, edges[0] + 0.5, bins + 1)

    ref_counts, _ = np.histogram(np.clip(ref, edges[0], edges[-1]), bins=edges)
    cur_counts, _ = np.histogram(np.clip(cur, edges[0], edges[-1]), bins=edges)
    ref_p = np.clip(ref_counts / ref_counts.sum(), epsilon, None)
    cur_p = np.clip(cur_counts / cur_counts.sum(), epsilon, None)
    ref_p, cur_p = ref_p / ref_p.sum(), cur_p / cur_p.sum()
    psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
    out_of_range = float(np.mean((cur < ref.min()) | (cur > ref.max())))
    return {"psi": psi, "out_of_range": out_of_range, "n_reference": int(ref.size),
            "n_current": int(cur.size)}


def status_for(psi: float, warn: float, alert: float) -> str:
    if psi >= alert:
        return "alert"
    return "warn" if psi >= warn else "stable"


def _numeric(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)


def _insufficient(method: str, n_ref: int, n_cur: int, min_rows: int) -> dict:
    return {"method": method, "statistic": None, "p_value": None, "drifted": False,
            "status": "insufficient", "n_reference": n_ref, "n_current": n_cur,
            "min_rows": min_rows}


def ks_drift(reference: pd.Series, current: pd.Series, min_rows: int = 30,
             p_level: float = P_VALUE_LEVEL, wasserstein_level: float = WASSERSTEIN_LEVEL,
             ks_max_reference_rows: int = KS_MAX_REFERENCE_ROWS) -> dict:
    """Drift test for one numeric feature; the method depends on the reference size."""
    ref, cur = _numeric(reference), _numeric(current)
    large = ref.size > ks_max_reference_rows
    method = "wasserstein_normalised" if large else "ks_2samp"
    if ref.size < min_rows or cur.size < min_rows:
        return _insufficient(method, int(ref.size), int(cur.size), min_rows)
    if large:
        spread = float(np.std(ref, ddof=1))
        distance = float(stats.wasserstein_distance(ref, cur))
        value = distance / spread if spread > 0 else (0.0 if distance == 0 else float("inf"))
        drifted = value >= wasserstein_level
        out = {"statistic": value, "p_value": None, "threshold": wasserstein_level}
    else:
        result = stats.ks_2samp(ref, cur)
        drifted = bool(result.pvalue <= p_level)
        out = {"statistic": float(result.statistic), "p_value": float(result.pvalue),
               "threshold": p_level}
    return {"method": method, **out, "drifted": drifted, "status": "alert" if drifted else "stable",
            "n_reference": int(ref.size), "n_current": int(cur.size)}


def chi2_drift(reference: pd.Series, current: pd.Series, min_rows: int = 30,
               p_level: float = P_VALUE_LEVEL) -> dict:
    """Chi-squared test of homogeneity for one categorical feature (counts per category)."""
    ref, cur = reference.dropna().astype(str), current.dropna().astype(str)
    if len(ref) < min_rows or len(cur) < min_rows:
        return _insufficient("chi2_contingency", int(len(ref)), int(len(cur)), min_rows)
    table = pd.DataFrame({"reference": ref.value_counts(), "current": cur.value_counts()}).fillna(0)
    if len(table) < 2:                      # one category in both samples: nothing can differ
        statistic, p_value = 0.0, 1.0
    else:
        chi2, p_value, _, _ = stats.chi2_contingency(table.to_numpy())
        statistic, p_value = float(chi2), float(p_value)
    drifted = bool(p_value <= p_level)
    return {"method": "chi2_contingency", "statistic": statistic, "p_value": p_value,
            "threshold": p_level, "drifted": drifted, "status": "alert" if drifted else "stable",
            "n_reference": int(len(ref)), "n_current": int(len(cur)),
            "reference_share": (table["reference"] / table["reference"].sum()).round(4).to_dict(),
            "current_share": (table["current"] / table["current"].sum()).round(4).to_dict()}


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down), returned in the input order, capped at 1."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def apply_multiple_testing(features: dict[str, dict], method: str, p_level: float = P_VALUE_LEVEL) -> None:
    """Adjust the p-values of all p-value-based tests in a report together and update ``drifted``/``status``."""
    tested = [name for name, r in features.items() if r.get("p_value") is not None]
    for name in tested:
        features[name]["p_adjusted"] = features[name]["p_value"]
    if method == "holm" and tested:
        for name, adjusted in zip(tested, holm_adjust([features[n]["p_value"] for n in tested]), strict=True):
            features[name]["p_adjusted"] = adjusted
    elif method not in ("holm", "none"):
        raise ValueError(f"unknown multiple_testing method {method!r}; expected 'holm' or 'none'")
    for name in tested:
        drifted = bool(features[name]["p_adjusted"] <= p_level)
        features[name]["drifted"] = drifted
        features[name]["status"] = "alert" if drifted else "stable"


def select_reference(labelled: pd.DataFrame, months: Iterable[int]) -> pd.DataFrame:
    """Labelled rows whose ``date`` falls in the given calendar months (features only are used)."""
    month_of = pd.to_datetime(labelled["date"]).dt.month
    return labelled[month_of.isin([int(m) for m in months])]


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, cfg: dict) -> dict:
    """KS / Wasserstein / chi-squared per feature, PSI as a secondary field, and an overall status.

    ``alert_features`` and ``drifted_features`` list the features the new tests flag;
    ``psi_alert_features`` lists those above the PSI alert level (informational only).
    Too few current rows -> overall status ``insufficient_data``.
    """
    mon = cfg["monitoring"]
    min_rows = mon["min_rows"]
    if len(current) < min_rows:
        return {"status": "insufficient_data", "n_current": int(len(current)),
                "n_reference": int(len(reference)), "min_rows": min_rows, "features": {},
                "alert_features": [], "drifted_features": [], "psi_alert_features": [],
                "max_psi": 0.0}
    features: dict[str, dict] = {}
    for feature in mon["features"]:
        result = ks_drift(reference[feature], current[feature], min_rows=min_rows)
        try:
            psi = calculate_psi(reference[feature], current[feature], bins=mon["psi_bins"])
            psi["psi_status"] = status_for(psi["psi"], mon["psi_warn"], mon["psi_alert"])
        except ValueError:
            psi = {"psi": None, "out_of_range": None, "psi_status": "insufficient"}
        features[feature] = {**psi, **result}
    for feature in mon.get("categorical_features", DEFAULT_CATEGORICAL):
        if feature in reference.columns and feature in current.columns:
            features[feature] = chi2_drift(reference[feature], current[feature], min_rows=min_rows)
    apply_multiple_testing(features, mon.get("multiple_testing", "holm"))
    drifted = sorted(f for f, r in features.items() if r["drifted"])
    psi_values = [r["psi"] for r in features.values() if r.get("psi") is not None]
    psi_alert = sorted(f for f, r in features.items() if r.get("psi_status") == "alert")
    return {"status": "alert" if drifted else "stable", "n_current": int(len(current)),
            "n_reference": int(len(reference)), "features": features,
            "alert_features": drifted, "drifted_features": drifted,
            "psi_alert_features": psi_alert,
            "max_psi": float(max(psi_values)) if psi_values else 0.0}
