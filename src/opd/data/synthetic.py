"""Synthetic OPD data: a calibrated generator, a seeded fault injector, and a check of the cleaning code.

Everything here produces SYNTHETIC data. It tests the pipeline (does cleaning find the faults, does the
model cope with a shift it has never seen); it says nothing about a real hospital. Coefficients come from
``config/synth.yaml``: two regimes were measured on the project's real-looking labelled rows, two are
invented assumptions and are labelled as such in the file.

The wait follows the structure measured on the real rows: roughly linear in the inputs (R2 about 0.95)
with noise of about 5 minutes, not the textbook queue formula, which did not fit that data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from opd.config import project_root
from opd.data.schema import TARGET

FEATURE_ORDER = ["record_id", "date", "patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min",
                 "lab_tests_pending", "distance_km", "department", "wing", TARGET, "source"]


def load_synth_config(root: Path | None = None) -> dict:
    path = (root or project_root()) / "config" / "synth.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def evaluation_overrides(synth_cfg: dict) -> dict:
    """Evaluation settings for the synthetic year, from its roles: merge into ``cfg["evaluation"]``.

    The same guard (``decision_backtest``) then protects the untouched final months of the synthetic data.
    """
    roles = synth_cfg["roles"]
    return {"first_test_month": 3, "last_test_month": max(roles["final_test_months"]),
            "tune_until_month": max(roles["tune_months"]), "select_until_month": max(roles["select_months"]),
            "final_test_month": min(roles["final_test_months"])}


def _regime_of(cfg: dict, month: int) -> dict:
    for regime in cfg["regimes"]:
        if month in regime["months"]:
            return regime
    raise ValueError(f"no regime covers month {month}")


def _month_frame(rng: np.random.Generator, cfg: dict, month: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
    regime, feat, n = _regime_of(cfg, month), cfg["features"], len(dates)
    patients = rng.integers(regime["patients_ahead"][0], regime["patients_ahead"][1] + 1, n)
    doctors = rng.integers(feat["doctors_on_duty"][0], feat["doctors_on_duty"][1] + 1, n)
    hour = rng.integers(feat["arrival_hour"][0], feat["arrival_hour"][1] + 1, n)
    consult = rng.uniform(*feat["avg_consult_min"], n).round(1)
    lab = rng.integers(feat["lab_tests_pending"][0], feat["lab_tests_pending"][1] + 1, n).astype(float)
    distance = rng.uniform(*feat["distance_km"], n).round(1)
    department = rng.choice(list(feat["department"]), n, p=list(feat["department"].values()))
    wing = rng.choice(list(feat["wing"]), n, p=list(feat["wing"].values()))

    c = regime["coef"]
    mean = (c["const"] + c["patients"] * patients + c["doctors"] * doctors + c["consult"] * consult
            + c["lab"] * lab + c["distance"] * distance + c["hour"] * hour
            + np.where(department == "Orthopaedics", c["Orthopaedics"], 0.0)
            + np.where(department == "Paediatrics", c["Paediatrics"], 0.0)
            + np.where(wing == "New Wing", c["New Wing"], 0.0) + np.where(wing == "Old Wing", c["Old Wing"], 0.0))
    sd = np.array([regime["noise_sd"][w] for w in wing])
    wait = np.clip(np.round(mean + rng.normal(0.0, sd)), *cfg["wait_clip_min"])
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "patients_ahead": patients,
                         "doctors_on_duty": doctors, "arrival_hour": hour, "avg_consult_min": consult,
                         "lab_tests_pending": lab, "distance_km": distance, "department": department,
                         "wing": wing, TARGET: wait})


def generate_clean(cfg: dict | None = None, seed: int | None = None) -> pd.DataFrame:
    """The fault-free ground truth: one calendar year, in date order, with a regime per month."""
    cfg = cfg or load_synth_config()
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    days = pd.date_range(cfg["start_date"], periods=365, freq="D")
    parts = []
    for month in range(1, 13):
        month_days = days[days.month == month]
        counts = rng.poisson(cfg["rows_per_day"], len(month_days))
        visit_dates = pd.DatetimeIndex(np.repeat(month_days.to_numpy(), counts))
        parts.append(_month_frame(rng, cfg, month, visit_dates))
    frame = pd.concat(parts, ignore_index=True)
    frame.insert(0, "record_id", [f"{cfg['id_prefix']}{i:06d}" for i in range(1, len(frame) + 1)])
    frame["source"] = "synthetic"
    return frame[FEATURE_ORDER]


def inject_faults(clean: pd.DataFrame, cfg: dict | None = None, seed: int | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A raw copy with seeded faults, plus a log of every one (record_id, fault, original, injected)."""
    cfg = cfg or load_synth_config()
    f = cfg["faults"]
    rng = np.random.default_rng((cfg["seed"] if seed is None else seed) + 1)
    raw, log = clean.copy(), []
    month = pd.to_datetime(raw["date"]).dt.month.to_numpy()

    def note(rows: np.ndarray, column: str, fault: str, original: pd.Series, new: pd.Series) -> None:
        for i, (before, after) in zip(rows, zip(original, new, strict=True), strict=True):
            log.append({"record_id": raw.at[i, "record_id"], "fault": fault, "column": column,
                        "original": before, "injected": after})

    def pick(rate: float, pool: np.ndarray | None = None) -> np.ndarray:
        pool = np.arange(len(raw)) if pool is None else pool
        return np.sort(rng.choice(pool, int(round(rate * len(raw))), replace=False))

    rows = pick(f["distance_in_metres_rate"])
    original = raw.loc[rows, "distance_km"].copy()
    raw.loc[rows, "distance_km"] = raw.loc[rows, "distance_km"] * 1000
    note(rows, "distance_km", "unit_slip", original, raw.loc[rows, "distance_km"])

    rows = pick(f["sentinel_rate"])
    original = raw.loc[rows, "avg_consult_min"].copy()
    raw.loc[rows, "avg_consult_min"] = -999.0
    note(rows, "avg_consult_min", "sentinel", original, raw.loc[rows, "avg_consult_min"])

    rows = pick(f["typo_rate"], np.flatnonzero(raw[TARGET].to_numpy() > 25))
    original = raw.loc[rows, TARGET].copy()
    raw.loc[rows, TARGET] = raw.loc[rows, TARGET] * 10
    note(rows, TARGET, "target_typo", original, raw.loc[rows, TARGET])

    for block in f["stuck_blocks"]:
        in_month = np.flatnonzero(month == block["month"])
        start = int(rng.integers(0, len(in_month) - block["length"]))
        rows = in_month[start:start + block["length"]]
        original = raw.loc[rows, block["column"]].copy()
        raw.loc[rows, block["column"]] = float(block["value"])
        note(rows, block["column"], "stuck_sensor", original, raw.loc[rows, block["column"]])

    # exact duplicates are inserted right after the row they copy
    rows = pick(f["duplicate_rate"])
    copies = raw.loc[rows].copy()
    note(rows, "*", "duplicate_row", copies["record_id"], copies["record_id"])
    order = np.concatenate([np.arange(len(raw)), rows + 0.5])
    raw = pd.concat([raw, copies], ignore_index=True)
    raw = raw.iloc[np.argsort(order, kind="stable")].reset_index(drop=True)
    return raw, pd.DataFrame(log)


def check_cleaning(raw: pd.DataFrame, clean: pd.DataFrame, cleaned: pd.DataFrame, log: pd.DataFrame) -> dict:
    """Compare what the cleaning code did with what was injected, per fault type.

    ``cleaned`` is the output of the project's cleaning pipeline on ``raw``. For each fault: how many were
    injected, how many ended up repaired or flagged correctly, and how many *good* values were changed by
    mistake (false positives). Matching is by record_id.
    """
    truth = clean.set_index("record_id")
    out = cleaned.drop_duplicates("record_id").set_index("record_id")
    report: dict = {}
    by_fault = {k: g for k, g in log.groupby("fault")}

    def hit_rate(fault: str, ok: pd.Series) -> dict:
        n = len(by_fault.get(fault, []))
        return {"injected": n, "handled": int(ok.sum()), "missed": n - int(ok.sum())}

    g = by_fault["unit_slip"]
    report["unit_slip"] = hit_rate("unit_slip", np.isclose(out.loc[g["record_id"], "distance_km"].to_numpy(),
                                                            truth.loc[g["record_id"], "distance_km"].to_numpy(),
                                                            atol=0.05))
    g = by_fault["sentinel"]
    report["sentinel"] = hit_rate("sentinel", out.loc[g["record_id"], "avg_consult_min"].isna())
    g = by_fault["stuck_sensor"]
    report["stuck_sensor"] = hit_rate("stuck_sensor", out.loc[g["record_id"], "lab_tests_pending"].isna())
    g = by_fault["target_typo"]
    report["target_typo"] = hit_rate("target_typo", np.isclose(out.loc[g["record_id"], TARGET].to_numpy(),
                                                                truth.loc[g["record_id"], TARGET].to_numpy()))
    n_dupes = len(by_fault["duplicate_row"])
    report["duplicate_row"] = {"injected": n_dupes, "handled": len(raw) - len(cleaned),
                               "missed": n_dupes - (len(raw) - len(cleaned))}

    # false positives: values that were fine in the raw data but changed by cleaning
    faulty = lambda fault: set(by_fault[fault]["record_id"])  # noqa: E731
    good = out.index.difference(sorted(faulty("target_typo")))
    changed_wait = ~np.isclose(out.loc[good, TARGET].to_numpy(), raw.drop_duplicates("record_id").set_index(
        "record_id").loc[good, TARGET].to_numpy())
    report["false_positives"] = {
        "good_waits_changed_by_typo_rule": int(changed_wait.sum()),
        "good_waits_above_200": int((truth[TARGET] > 200).sum()),
        "good_distances_changed": int((~np.isclose(
            out.loc[out.index.difference(sorted(faulty("unit_slip"))), "distance_km"].to_numpy(),
            truth.loc[out.index.difference(sorted(faulty("unit_slip"))), "distance_km"].to_numpy(), atol=0.05)).sum()),
        "good_lab_values_blanked": int(
            (out.loc[out.index.difference(sorted(faulty("stuck_sensor"))), "lab_tests_pending"].isna()).sum()),
    }
    return report
