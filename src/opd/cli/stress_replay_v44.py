"""Gating stress replay of the V4 serving path for Amendment V4-4: arm A (hierarchy off) against arm B (hierarchy on).

    python -m opd.cli.stress_replay_v44 [--out results/v4/stress_v44] [--smoke] [--seed N] [--workers 4]

The protocol is ``docs/AMENDMENT_V4-4_HIERARCHY_REEVAL.md`` (pre-registration with Erratum 1). It is binding and is not edited.
The run refuses to start (exit 3) if that file is missing, or, for a non-smoke run, if its sha256 differs from the one
registered here. The sha256 of the protocol and of ``results/v4/hierarchy_r.json`` go into the results.

SYNTHETIC OR REPLAYED SCENARIOS, NOT A REAL CLINIC. The gating scenarios use the generator in ``config/synth.yaml`` (the
registered seed 20261204); the report-only July regression checks replay the project's labelled data. They test the method;
they say nothing about a real hospital.

Reused from the V4-3 harness (``opd.cli.stress_replay``, not modified): the replay loop (feedback arrives 5 rows after its
prediction, simulated clock), the pipeline construction (V4 profile, hierarchy on/off, ``r_file``), the metric helpers and
the criteria 1, 5 and 6. Nothing in the models, the pipeline or the store is touched and no constant is changed (r, sigma, c,
kappa_s, gamma, ACI bounds, alpha, lambda, headline_blend, window all come from config/v4 and the frozen json). There are NO
B_low / B_high arms.

ISOLATION. Every scenario x arm is its own job in its own spawned process, with its own temporary SQLite store and the
simulated clock. The models are trained once in the parent and only read by the jobs. A job is a pure function of its rows,
model directory and settings, so the numbers do not depend on ``--workers`` or on the order of the jobs (checked on the smoke
run by running one scenario with 1 and with 2 workers).

SEEDS. The synthetic data seed is ``--seed`` (default 20261204, the registered one). The model seed is
``cfg["model"]["random_state"]`` set to 43 on a copy of the config: ``train.fit_final`` reads exactly that key and hands it to
``HybridModel(seed=...)`` (and the plain challenger), which passes it as ``random_state`` to every HistGradientBoosting head.
That is the only seed route into model training. (Whether the heads actually consume the seed is not checked: without
early stopping or subsampling sklearn's histogram boosting does not draw random numbers.) The July regression models
keep the config seed (42) so that they are the V4-3 models and the regression check is like for like.

SCENARIOS (gating, 'Gating scenarios and data' of the amendment). Models: the synthetic baseline regime trained on months 1-5
and calibrated on month 6 (as in V4-3) at 20 rows per day, used for S1'-S5' and S7'.
  S1'  'surge' months 7-8 at 5 rows per day (only the replay density differs; the model is the 20-per-day one).
  S2'  'surge' months 7-8 at 20 rows per day.
  S3'  'surge' (7-8) THEN 'recovery' (9-10) at 20 rows per day as one stream, scored on the recovery part.
  S4'  'new_shock' months 11-12 at 20 rows per day.
  S5'  the S2' rows; from row 30 on, every third row (positions 32, 35, 38, ... counting from 0, i.e. the third row of each
       block after the first 30, the same convention as V4-3's every-second-row rule) comes from the new site 'site-new'.
  S7'  as S2' with the surge New Wing outcome noise doubled (noise_sd 8.0 -> 16.0).
  S6'  a stable BASELINE month that is neither training nor calibration data. Choice made here and documented: a separate
       synthetic model is trained on baseline months 1-4 and calibrated on month 5; month 6 of the baseline (20 rows per
       day) is replayed. The first five feedbacks are forced to 0 minutes. One fixed probe request per wing (the first month-6
       row of that wing) is re-predicted before the first feedback and after every feedback; the criterion is judged on the
       maximum over the probes. Coverage and MAE are scored against the TRUE waits.
REPORT-ONLY regression checks (never gate): 'S1-July' and 'S5-July', the July real-schema scenarios S1 and S5 of V4-3 exactly
as defined there (trained Jan-May, calibrated June, replay July; S5 = every second row after the first 40 from 'site-new').

CRITERIA (amendment, boundaries count as met; a 1e-9 slack covers float rounding except in 4a, which is B + 1e-9):
  (1) overall coverage of B in [0.75, 0.88] in every gating scenario;
  (2) worst-wing coverage of B >= min(A's worst wing + 0.10, 0.75) and >= 0.70 in every gating scenario;
  (3a) MAE of the shown MEDIAN of B <= 1.05 x that of A;  (3b) headline MAE of B - 0.05 max(0, Wbar_B - Wbar_A) <= 1.05 x
       headline MAE of A, with Wbar = mean(high - median) over the scored rows (shown values), every gating scenario;
  (4a) S6': the largest |total_offset_move| of B over all feedbacks <= B + 1e-9, B = k(1) c sigma from the frozen constants;
  (4b) S6': the largest |log(estimate after / estimate before)| of any probe over any single feedback <= 1.25 B (the logged,
       unrounded headline estimate);
  (5) S5': first-20 coverage of site-new >= B's coverage of the established site's New-Wing rows over the same rows - 0.10;
  (6) S3': mean |log offset| of New Wing over the last 20 recovery outcomes <= 0.5 x the peak |log offset| during surge.
4a is gated on S6' as the task fixes it; the largest move in every other scenario is reported beside it.
Decision rule, mechanical: all gates pass -> the flag may be enabled by a dated config amendment; any gate fails -> the flag
stays off, no V4-5 on these seeds or constants.

Run-once rule: one smoke run (harness check, its metrics are not read), then one gating run. A criterion FAIL is final.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import platform
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import opd
from opd.calibration.shrinkage import shrinkage_factor
from opd.cli import stress_replay as sr
from opd.cli.benchmark import configure_from_champion
from opd.cli.simulate import FEEDBACK_DELAY_ROWS, build_models
from opd.config import load_config, project_root
from opd.data.synthetic import generate_clean, load_synth_config
from opd.serving.store import Store

AMENDMENT_FILE = "docs/AMENDMENT_V4-4_HIERARCHY_REEVAL.md"
AMENDMENT_SHA256 = "d48207993f9c5339c8d25b82b5fce6066c482f27a1357e7c9ab70505d6d3f47c"
HIERARCHY_R_FILE = sr.HIERARCHY_R_FILE
HIERARCHY_R_SHA256_IN_AMENDMENT = "687257856a07b076d291565397e93366e018b778804facdc13ae1a82684f5027"
DEFAULT_OUT = "results/v4/stress_v44"
RESULTS_JSON, RESULTS_MD = "stress_v44_results.json", "STRESS_V44_RESULTS.md"

REGISTERED_SEED = 20261204
MODEL_RANDOM_STATE = 43
GATING = ("S1'", "S2'", "S3'", "S4'", "S5'", "S6'", "S7'")
REPORT_ONLY = ("S1-July", "S5-July")
ALL_KEYS = GATING + REPORT_ONLY
ARMS = ("A", "B")

COVERAGE_BAND = (0.75, 0.88)
WORST_WING_GAIN, WORST_WING_CAP, WORST_WING_FLOOR = 0.10, 0.75, 0.70
MAE_RATIO = 1.05
HEADLINE_WIDTH_COEF = 0.05          # headline_blend x (2 x 0.6 - 1) = 0.25 x 0.2, the config's declared "~P60"
MOVE_SLACK = 1e-9                   # 4a: <= B + 1e-9
PROBE_BOUND_FACTOR = 1.25           # 4b: <= 1.25 x B
EPS = sr.EPS

ROWS_PER_DAY = {"S1'": 5, "default": 20}
SMOKE_ROWS_PER_DAY, SMOKE_ROWS = 6, 60
S5_START, S5_EVERY = 30, 3
JULY_S5_START, JULY_S5_EVERY = sr.NEW_SITE_START, 2
S6_TRAIN_THROUGH, S6_CALIBRATION_MONTH, S6_REPLAY_MONTH = 4, 5, 6
SYNTH_CALIBRATION_MONTH = sr.SYNTH_CALIBRATION_MONTH
REAL_CALIBRATION_MONTH = sr.S1_TRAIN_THROUGH + 1

SCENARIO_NOTE = ("SYNTHETIC OR REPLAYED SCENARIOS, NOT A REAL CLINIC: the gating scenarios are generator regimes "
                 "(config/synth.yaml), the report-only July checks replay the project's labelled data. They test the method.")


# ------------------------------------------------------------------------------------------------ start gate
def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def start_gate(root: Path, smoke: bool, amendment_file: str = AMENDMENT_FILE, expected: str = AMENDMENT_SHA256) -> dict:
    """The protocol file must exist; a non-smoke run also needs its sha256 to be the registered one."""
    path = root / amendment_file
    if not path.is_file():
        return {"ok": False, "reason": f"protocol file missing: {path}", "path": str(path), "sha256": None,
                "expected": expected}
    digest = file_sha256(path)
    matches = digest == expected
    ok = matches or smoke
    return {"ok": ok, "reason": None if ok else "protocol file sha256 differs from the registered one", "path": str(path),
            "sha256": digest, "expected": expected, "matches": matches}


# ------------------------------------------------------------------------------------------------ pure criteria
def move_bound(r: float, sigma: float, c: float) -> float:
    """B = k(1) c sigma with k(1) = 1 / (1 + 1/r) = r / (r + 1): the most one outcome may move the total log offset."""
    return float(shrinkage_factor(1, r) * (c * sigma))


def _verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def criterion_1(coverage_b: Mapping[str, float]) -> dict:
    """(1) overall coverage of B in [0.75, 0.88] in every gating scenario."""
    low, high = COVERAGE_BAND
    rows = {s: {"coverage_b": c, "pass": c is not None and low - EPS <= c <= high + EPS} for s, c in coverage_b.items()}
    passed = all(r["pass"] for r in rows.values()) and bool(rows)
    return {"id": "1", "result": _verdict(passed), "pass": passed, "per_scenario": rows}


def worst_wing_requirement(worst_a: float) -> float:
    """min(A's worst wing + 0.10, 0.75)."""
    return min(worst_a + WORST_WING_GAIN, WORST_WING_CAP)


def criterion_2(worst_a: Mapping[str, float], worst_b: Mapping[str, float]) -> dict:
    """(2) worst-wing coverage of B >= min(A's worst wing + 0.10, 0.75) and >= 0.70 in every gating scenario."""
    rows = {}
    for s, b in worst_b.items():
        a = worst_a[s]
        need = worst_wing_requirement(a)
        relative_ok = b >= need - EPS
        floor_ok = b >= WORST_WING_FLOOR - EPS
        rows[s] = {"worst_wing_a": a, "worst_wing_b": b, "required_b": need, "relative_ok": relative_ok,
                   "floor_ok": floor_ok, "pass": bool(relative_ok and floor_ok)}
    passed = all(r["pass"] for r in rows.values()) and bool(rows)
    return {"id": "2", "result": _verdict(passed), "pass": passed, "per_scenario": rows}


def criterion_3a(median_mae_a: Mapping[str, float], median_mae_b: Mapping[str, float]) -> dict:
    """(3a) MAE of the shown median of B <= 1.05 x that of A."""
    rows = {s: {"median_mae_a": median_mae_a[s], "median_mae_b": b,
                "ratio": (b / median_mae_a[s]) if median_mae_a[s] else None,
                "pass": bool(b <= MAE_RATIO * median_mae_a[s] + EPS)} for s, b in median_mae_b.items()}
    passed = all(r["pass"] for r in rows.values()) and bool(rows)
    return {"id": "3a", "result": _verdict(passed), "pass": passed, "per_scenario": rows}


def adjusted_headline_mae(mae_b: float, wbar_a: float, wbar_b: float) -> float:
    """Headline MAE of B less 0.05 x max(0, Wbar_B - Wbar_A): the part of its MAE that is the price of the wider range."""
    return float(mae_b - HEADLINE_WIDTH_COEF * max(0.0, wbar_b - wbar_a))


def criterion_3b(mae_a: Mapping[str, float], mae_b: Mapping[str, float], wbar_a: Mapping[str, float],
                 wbar_b: Mapping[str, float]) -> dict:
    """(3b) headline MAE of B - 0.05 max(0, Wbar_B - Wbar_A) <= 1.05 x the headline MAE of A."""
    rows = {}
    for s, b in mae_b.items():
        adjusted = adjusted_headline_mae(b, wbar_a[s], wbar_b[s])
        rows[s] = {"mae_a": mae_a[s], "mae_b": b, "wbar_a": wbar_a[s], "wbar_b": wbar_b[s], "adjusted_mae_b": adjusted,
                   "limit": MAE_RATIO * mae_a[s], "ratio_raw": (b / mae_a[s]) if mae_a[s] else None,
                   "ratio_adjusted": (adjusted / mae_a[s]) if mae_a[s] else None,
                   "pass": bool(adjusted <= MAE_RATIO * mae_a[s] + EPS)}
    passed = all(r["pass"] for r in rows.values()) and bool(rows)
    return {"id": "3b", "result": _verdict(passed), "pass": passed, "per_scenario": rows}


def criterion_4a(max_abs_move_b: float | None, bound: float) -> dict:
    """(4a) the largest |total_offset_move| of any single feedback is <= B (+ 1e-9)."""
    passed = max_abs_move_b is not None and max_abs_move_b <= bound + MOVE_SLACK
    return {"id": "4a", "result": _verdict(bool(passed)), "pass": bool(passed), "max_abs_total_offset_move_b": max_abs_move_b,
            "bound_B": bound, "limit": bound + MOVE_SLACK,
            "note": None if max_abs_move_b is not None else "no total_offset_move was reported: counted as FAIL"}


def criterion_4b(max_log_ratio: float | None, bound: float) -> dict:
    """(4b) the largest |log ratio| of a probe's headline estimate over any single feedback is <= 1.25 B."""
    limit = PROBE_BOUND_FACTOR * bound
    passed = max_log_ratio is not None and max_log_ratio <= limit + EPS
    return {"id": "4b", "result": _verdict(bool(passed)), "pass": bool(passed), "max_abs_log_ratio_b": max_log_ratio,
            "limit_1_25_B": limit, "relative_equivalent": None if max_log_ratio is None else math.expm1(max_log_ratio),
            "note": None if max_log_ratio is not None else "probe moves not available: counted as FAIL"}


CRITERIA_TEXT = {
    "1": "overall coverage of B in [0.75, 0.88] in every gating scenario",
    "2": "worst-wing coverage of B >= min(A's worst wing + 0.10, 0.75) and >= 0.70 in every gating scenario",
    "3a": "MAE of the shown median of B <= 1.05 x that of A in every gating scenario",
    "3b": ("headline MAE of B - 0.05 x max(0, Wbar_B - Wbar_A) <= 1.05 x headline MAE of A in every gating scenario "
           "(Wbar = mean(high - median) over the scored rows)"),
    "4a": "S6': the largest |change of the total log offset| from any single feedback <= B = k(1) c sigma (+1e-9)",
    "4b": "S6': the largest |log ratio| of a probe's headline estimate over any single feedback <= 1.25 B",
    "5": ("S5': first-20 coverage of site-new >= (B's coverage of the established site's New-Wing rows over the same "
          "rows) - 0.10"),
    "6": ("S3': mean |log offset| of New Wing over the last 20 recovery outcomes <= 0.5 x the peak |log offset| during "
          "surge"),
}
CRITERIA_ORDER = ("1", "2", "3a", "3b", "4a", "4b", "5", "6")


def evaluate_criteria(results: Mapping[str, Mapping[str, dict]], bound: float) -> dict:
    """All gates from ``results[scenario][arm]`` metrics, gating scenarios only."""
    scored = [s for s in GATING if s in results]

    def arm(s: str, a: str, key: str):
        return results[s][a][key]

    out = {
        "1": criterion_1({s: arm(s, "B", "coverage") for s in scored}),
        "2": criterion_2({s: arm(s, "A", "worst_wing_coverage") for s in scored},
                         {s: arm(s, "B", "worst_wing_coverage") for s in scored}),
        "3a": criterion_3a({s: arm(s, "A", "mae_median") for s in scored}, {s: arm(s, "B", "mae_median") for s in scored}),
        "3b": criterion_3b({s: arm(s, "A", "mae") for s in scored}, {s: arm(s, "B", "mae") for s in scored},
                           {s: arm(s, "A", "wbar") for s in scored}, {s: arm(s, "B", "wbar") for s in scored}),
    }
    s6 = results.get("S6'", {}).get("B", {})
    out["4a"] = criterion_4a((s6.get("moves") or {}).get("max_abs_total_offset_move"), bound)
    out["4b"] = criterion_4b((s6.get("probe_log_ratio") or {}).get("max_over_probes"), bound)
    five = results.get("S5'", {}).get("B", {}).get("site_new", {})
    out["5"] = sr.criterion_5(five.get("first20_coverage"), five.get("comparator_established_new_wing"),
                              five.get("first20_n", 0), five.get("comparator_n", 0))
    out["5"]["id"] = "5"
    offset = results.get("S3'", {}).get("B", {}).get("offset", {})
    out["6"] = sr.criterion_6(offset.get("new_wing_mean_abs_last20_recovery"), offset.get("new_wing_peak_abs_surge"))
    out["6"]["id"] = "6"
    for key in CRITERIA_ORDER:
        out[key]["text"] = CRITERIA_TEXT[key]
    out["all_pass"] = all(out[k]["pass"] for k in CRITERIA_ORDER)
    out["decision"] = decision_line(out["all_pass"])
    out["failed"] = [k for k in CRITERIA_ORDER if not out[k]["pass"]]
    return out


DECISION_PASS = "All gates pass -> the flag may be enabled by a dated config amendment."
DECISION_FAIL = "Any gate fails -> the flag stays off; no V4-5 on these seeds or constants."


def decision_line(all_pass: bool) -> str:
    return DECISION_PASS if all_pass else DECISION_FAIL


# ------------------------------------------------------------------------------------------------ data and scenarios
def new_site_flags(n: int, start: int, every: int) -> list[bool]:
    """True for the rows that come from the new site: positions i >= start with (i - start) % every == every - 1
    (every=2 and start=40 gives rows 41, 43, ... as in V4-3; every=3 and start=30 gives 32, 35, 38, ...)."""
    return [i >= start and (i - start) % every == every - 1 for i in range(n)]


def make_synth_frames(seed: int, smoke: bool) -> tuple[dict[str, pd.DataFrame], dict]:
    """The generator's year at 20 rows per day ('base'), at 5 per day ('base5', S1'), and 'base' with the surge New Wing
    noise doubled ('noisy', S7'). The seed is the same for all; only ``rows_per_day`` (and the noise) is overridden in a copy."""
    cfg = load_synth_config()
    cfg["seed"] = seed

    def with_rate(rate: int, noisy: bool = False) -> pd.DataFrame:
        copy_cfg = copy.deepcopy(cfg)
        copy_cfg["rows_per_day"] = SMOKE_ROWS_PER_DAY if smoke else rate
        if noisy:
            for regime in copy_cfg["regimes"]:
                if regime["name"] == "surge":
                    regime["noise_sd"]["New Wing"] = 2.0 * regime["noise_sd"]["New Wing"]
        return generate_clean(copy_cfg)

    frames = {"base": with_rate(ROWS_PER_DAY["default"]), "base5": with_rate(ROWS_PER_DAY["S1'"]),
              "noisy": with_rate(ROWS_PER_DAY["default"], noisy=True)}
    info = {"synth_seed": seed, "rows_per_day": {"S1'": SMOKE_ROWS_PER_DAY if smoke else ROWS_PER_DAY["S1'"],
                                                  "other_gating": SMOKE_ROWS_PER_DAY if smoke else ROWS_PER_DAY["default"]},
            "surge_new_wing_noise_sd_base": 8.0, "surge_new_wing_noise_sd_s7": 16.0}
    return frames, info


def month_rows(frame: pd.DataFrame, months: Sequence[int], cap: int | None) -> pd.DataFrame:
    month = pd.to_datetime(frame["date"]).dt.month
    return sr.cap_rows(frame[month.isin(list(months))].reset_index(drop=True), cap)


def build_synth_specs(frames: Mapping[str, pd.DataFrame], smoke: bool) -> dict[str, sr.Spec]:
    """The seven gating scenarios, built once so both arms replay the same rows. Spec.name is the V4-3 harness name where
    its ``compute_metrics`` keys a metric on it ('S3' = offset summary, 'S5' = site-new metrics)."""
    cap = SMOKE_ROWS if smoke else None
    half = None if cap is None else max(cap // 2, 1)
    base, base5, noisy = frames["base"], frames["base5"], frames["noisy"]
    new_wing = ("New Wing", "wing", "New Wing")
    specs: dict[str, sr.Spec] = {}
    specs["S1'"] = sr.Spec("S1", "'surge' months 7-8 at 5 rows per day", "synth", sr.rows_frame(month_rows(base5, (7, 8), cap)),
                           focus=new_wing)
    s2 = month_rows(base, (7, 8), cap)
    specs["S2'"] = sr.Spec("S2", "'surge' months 7-8 at 20 rows per day", "synth", sr.rows_frame(s2), focus=new_wing)
    surge, recovery = month_rows(base, (7, 8), half), month_rows(base, (9, 10), half)
    specs["S3'"] = sr.Spec("S3", "'surge' (7-8) THEN 'recovery' (9-10) at 20 rows per day, scored on the recovery part",
                           "synth", pd.concat([sr.rows_frame(surge, "surge"), sr.rows_frame(recovery, "recovery")],
                                              ignore_index=True), scored_part="recovery", focus=new_wing)
    specs["S4'"] = sr.Spec("S4", "'new_shock' months 11-12 at 20 rows per day (Paediatrics +14 in every wing)", "synth",
                           sr.rows_frame(month_rows(base, (11, 12), cap)), focus=("Paediatrics", "department", "Paediatrics"))
    specs["S5'"] = sr.Spec("S5", f"'surge' rows with a new site '{sr.NEW_SITE}' on every third row after row {S5_START}",
                           "synth", with_new_site(sr.rows_frame(s2), S5_START, S5_EVERY),
                           focus=(sr.NEW_SITE, "site", sr.NEW_SITE))
    s6 = sr.rows_frame(month_rows(base, (S6_REPLAY_MONTH,), cap))
    s6.loc[s6.index[:sr.FORCED_ZERO_FEEDBACKS], "sent"] = 0.0
    probes = {}
    for wing in ("Old Wing", "New Wing", "Annexe"):
        match = s6[s6["wing"] == wing]
        if len(match):
            probes[f"wing:{wing}"] = match["body"].iloc[0]
    specs["S6'"] = sr.Spec("S6", "a stable baseline month 6 (model trained on months 1-4, calibrated on month 5), the first "
                           "five feedbacks forced to 0 minutes, one probe per wing", "synth_s6", s6, probes=probes)
    specs["S7'"] = sr.Spec("S7", "as S2' with the New Wing outcome noise doubled (surge noise_sd 8.0 -> 16.0)", "synth",
                           sr.rows_frame(month_rows(noisy, (7, 8), cap)), focus=new_wing)
    return specs


def with_new_site(rows: pd.DataFrame, start: int, every: int) -> pd.DataFrame:
    rows = rows.copy()
    flags = new_site_flags(len(rows), start, every)
    rows["site"] = [sr.NEW_SITE if f else sr.DEFAULT_SITE for f in flags]
    rows["body"] = [{**b, "site": s} for b, s in zip(rows["body"], rows["site"], strict=True)]
    return rows


def build_july_specs(real_frame: pd.DataFrame, cfg: dict, smoke: bool) -> dict[str, sr.Spec]:
    """REPORT-ONLY: V4-3's S1 and S5 on the July real-schema data, unchanged."""
    cap = SMOKE_ROWS if smoke else None
    july = sr.cap_rows(sr.real_month(real_frame, sr.S1_TRAIN_THROUGH + 2, cfg["evaluation"]["final_test_month"]), cap)
    specs = {"S1-July": sr.Spec("S1", "REPORT ONLY: July surge, real-schema labelled data (trained Jan-May, calibrated June)",
                                "real", sr.rows_frame(july), focus=("New Wing", "wing", "New Wing"))}
    specs["S5-July"] = sr.Spec("S5", "REPORT ONLY: July rows with 'site-new' on every second row after the first 40", "real",
                               with_new_site(sr.rows_frame(july), JULY_S5_START, JULY_S5_EVERY),
                               focus=(sr.NEW_SITE, "site", sr.NEW_SITE))
    return specs


# ------------------------------------------------------------------------------------------------ one job (one process)
def plain(value):
    return sr._clean(value)


def probe_log_ratios(series: Mapping[str, Sequence[float]]) -> dict:
    """Per probe the largest |log(e_t / e_{t-1})| over consecutive single feedbacks (the series starts with the estimate before
    the first feedback); None for a probe with a non-positive or missing estimate."""
    by_probe = {}
    for name, values in series.items():
        arr = np.asarray(values, dtype=float)
        if len(arr) < 2 or not np.all(arr > 0.0):
            by_probe[name] = {"max_abs_log_ratio": None, "n_feedbacks": max(len(arr) - 1, 0)}
            continue
        steps = np.abs(np.diff(np.log(arr)))
        by_probe[name] = {"max_abs_log_ratio": float(steps.max()), "n_feedbacks": int(len(steps)),
                          "argmax_feedback": int(steps.argmax()) + 1}
    values = [v["max_abs_log_ratio"] for v in by_probe.values()]
    overall = None if (not values or any(v is None for v in values)) else max(values)
    return {"by_probe": by_probe, "max_over_probes": overall}


def move_summary(moves: Sequence[float | None], bound: float) -> dict:
    present = [abs(float(m)) for m in moves if m is not None]
    return {"n_feedbacks": len(moves), "n_with_total_offset_move": len(present),
            "max_abs_total_offset_move": max(present) if present else None,
            "n_above_bound": int(sum(m > bound + MOVE_SLACK for m in present))}


def extra_metrics(frame: pd.DataFrame, spec: sr.Spec) -> dict:
    scored = frame if spec.scored_part is None else frame[frame["part"] == spec.scored_part]
    return {"mae_median": sr.mean_abs_error(scored["median"], scored["actual"]),
            "wbar": float(np.mean(scored["high"].to_numpy(dtype=float) - scored["median"].to_numpy(dtype=float)))}


def run_job(job: dict) -> dict:
    """One scenario x arm in this process: its own temporary SQLite store, the simulated clock of the V4-3 replay, a plain
    dict back. Module level so that it can be pickled for the spawned worker."""
    started = time.time()
    spec: sr.Spec = job["spec"]
    moves: list[float | None] = []
    with tempfile.TemporaryDirectory(prefix="opd-v44-", ignore_cleanup_errors=True) as tmp:
        store = Store(f"sqlite:///{(Path(tmp) / 'run.db').as_posix()}")
        try:
            pipe = sr.make_pipeline(Path(job["model_dir"]), store, job["setting"], Path(job["r_file"]))
            original = pipe.feedback

            def capture(request_id: str, actual: float) -> dict:
                response = original(request_id, actual)
                moves.append(response.get("total_offset_move"))          # present only with the hierarchy on
                return response

            pipe.feedback = capture
            frame, series = sr.replay(pipe, spec, job["tag"])
        finally:
            store.engine.dispose()
    metrics = sr.compute_metrics(frame, dataclasses.replace(spec, probes={}), {})     # the probes are handled below
    metrics.update(extra_metrics(frame, spec))
    metrics["moves"] = move_summary(moves, job["bound"])
    if spec.probes:
        metrics["probe_log_ratio"] = probe_log_ratios(series)
    metrics["runtime_seconds"] = round(time.time() - started, 1)
    return {"key": job["key"], "arm": job["arm"], "metrics": plain(metrics)}


def run_jobs(jobs: Sequence[dict], workers: int) -> dict[str, dict[str, dict]]:
    """Every job in its own spawned worker process (``workers`` at a time); results are keyed, so the order of completion
    and the worker count do not matter."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")            # inherited by the spawned workers; avoids oversubscription
    ordered = sorted(jobs, key=lambda j: -len(j["spec"].rows))
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=max(1, workers), maxtasksperchild=1) as pool:
        done = pool.map(run_job, ordered, chunksize=1)
    results: dict[str, dict[str, dict]] = {}
    for item in done:
        results.setdefault(item["key"], {})[item["arm"]] = item["metrics"]
    return results


def strip_runtime(value):
    if isinstance(value, dict):
        return {k: strip_runtime(v) for k, v in value.items() if k != "runtime_seconds"}
    if isinstance(value, list):
        return [strip_runtime(v) for v in value]
    return value


# ------------------------------------------------------------------------------------------------ run
def arm_settings(frozen: Mapping[str, float]) -> dict[str, dict]:
    full = sr.arm_settings(frozen)
    return {"A": full["A"], "B": full["B"]}                  # no B_low / B_high


def run(out_dir: Path, gate: dict, smoke: bool = False, seed: int = REGISTERED_SEED, workers: int = 4, log=print) -> dict:
    root = project_root()
    started = time.time()
    r_path = root / HIERARCHY_R_FILE
    frozen = json.loads(r_path.read_text(encoding="utf-8"))
    bound = move_bound(float(frozen["r"]), float(frozen["sigma"]), float(frozen["c"]))
    base_cfg = configure_from_champion(load_config(root), root)
    real_frame = pd.read_csv(root / base_cfg["paths"]["work_dir"] / "labelled.csv")
    frames, synth_info = make_synth_frames(seed, smoke)
    specs = {**build_synth_specs(frames, smoke), **build_july_specs(real_frame, base_cfg, smoke)}
    settings = arm_settings(frozen)
    log(f"move bound B = k(1) c sigma = {bound:.7f}; 1.25 B = {PROBE_BOUND_FACTOR * bound:.7f}")

    results: dict[str, dict[str, dict]]
    with tempfile.TemporaryDirectory(prefix="opd-stress-v44-", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        log("building models (the slow part of the start-up) ...")
        real_cfg = copy.deepcopy(base_cfg)                                  # config seed (42): the V4-3 models, like for like
        build_models(real_frame, real_cfg, work / "real", calibration_month=REAL_CALIBRATION_MONTH)
        base = frames["base"]
        month = pd.to_datetime(base["date"]).dt.month
        for name, train_cal in (("synth", SYNTH_CALIBRATION_MONTH), ("synth_s6", S6_CALIBRATION_MONTH)):
            synth_cfg = copy.deepcopy(base_cfg)
            synth_cfg["model"]["random_state"] = MODEL_RANDOM_STATE         # the seed route fit_final -> HybridModel(seed)
            build_models(base[month <= train_cal], synth_cfg, work / name, calibration_month=train_cal)
        model_dirs = {k: work / k / "champion" for k in ("real", "synth", "synth_s6")}
        jobs = [{"key": key, "arm": arm, "spec": specs[key], "setting": settings[arm], "model_dir": str(model_dirs[specs[key].model]),
                 "r_file": str(r_path), "bound": bound, "tag": f"j{i}{arm}"}
                for i, key in enumerate(ALL_KEYS) for arm in ARMS]
        log(f"running {len(jobs)} jobs (scenario x arm), each in its own process, {workers} at a time ...")
        results = run_jobs(jobs, workers)
        determinism = None
        if smoke:
            determinism = determinism_check(jobs, results, log)
    for key in ALL_KEYS:
        for arm in ARMS:
            m = results[key][arm]
            log(f"{key} arm {arm}: coverage {m['coverage']:.3f} mae {m['mae']:.2f} ({m['runtime_seconds']} s)")

    criteria = evaluate_criteria(results, bound)
    payload = {
        "meta": {
            "mode": "smoke" if smoke else "gating", "scenario_note": SCENARIO_NOTE,
            "protocol": {"file": AMENDMENT_FILE, "sha256": gate["sha256"], "registered_sha256": AMENDMENT_SHA256,
                         "matches_registered": bool(gate.get("matches"))},
            "hierarchy_r": {"file": HIERARCHY_R_FILE, "sha256": file_sha256(r_path),
                            "sha256_named_in_amendment": HIERARCHY_R_SHA256_IN_AMENDMENT,
                            "matches_amendment": file_sha256(r_path) == HIERARCHY_R_SHA256_IN_AMENDMENT},
            "seeds": {**synth_info, "registered_synth_seed": REGISTERED_SEED, "is_registered_seed": seed == REGISTERED_SEED,
                      "model_random_state_synth": MODEL_RANDOM_STATE,
                      "model_random_state_real_july_models": real_cfg["model"]["random_state"],
                      "model_seed_route": "cfg['model']['random_state'] -> train.fit_final -> HybridModel(seed=...) / "
                                          "PlainQuantileGBM(seed=...) -> HistGradientBoostingRegressor(random_state=...)",
                      "s5_new_site_rule": f"positions i >= {S5_START} with (i - {S5_START}) % {S5_EVERY} == {S5_EVERY - 1}; "
                                          "no random numbers",
                      "row_cap": SMOKE_ROWS if smoke else None},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "opd": opd.__version__, "platform": platform.platform()},
            "constants": {"r": frozen["r"], "sigma": frozen["sigma"], "c": frozen["c"], "kappa_s": frozen["kappa_s"],
                          "k1": float(shrinkage_factor(1, float(frozen["r"]))), "bound_B": bound,
                          "probe_limit_1_25_B": PROBE_BOUND_FACTOR * bound, "headline_width_coef": HEADLINE_WIDTH_COEF,
                          "feedback_delay_rows": FEEDBACK_DELAY_ROWS, "arms": settings},
            "workers": workers, "runtime_seconds": round(time.time() - started, 1),
            "determinism_check": determinism,
            "determinism_note": ("each scenario x arm is a pure function of its rows, model directory and settings and runs "
                                 "in its own process with its own SQLite store: the numbers do not depend on the worker "
                                 "count or the order of the jobs (verified on the smoke run only)"),
        },
        "scenarios": {k: {"description": specs[k].description, "n_rows": int(len(specs[k].rows)),
                          "gating": k in GATING, "arms": results[k]} for k in ALL_KEYS},
        "criteria": criteria,
    }
    write_outputs(payload, out_dir)
    return payload


def determinism_check(jobs: Sequence[dict], results: Mapping, log) -> dict:
    """Smoke only: run one scenario (S6', both arms) with 1 and with 2 workers and compare with the main run's numbers."""
    subset = [j for j in jobs if j["key"] == "S6'"]
    one, two = run_jobs(subset, 1), run_jobs(subset, 2)
    main_numbers = {"S6'": results["S6'"]}
    same = strip_runtime(one) == strip_runtime(two) == strip_runtime(main_numbers)
    log(f"determinism check (S6', workers 1 vs 2 vs the main run): {'identical' if same else 'DIFFERENT'}")
    return {"scenario": "S6'", "workers_compared": [1, 2, "main run"], "identical": bool(same)}


# ------------------------------------------------------------------------------------------------ output
def write_outputs(payload: Mapping, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned = plain(payload)
    (out_dir / RESULTS_JSON).write_text(json.dumps(cleaned, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / RESULTS_MD).write_text(render_markdown(cleaned), encoding="utf-8")


def _f(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def _scenario_rows(arms: Mapping[str, dict], key: str) -> list[list[str]]:
    a, b = arms["A"], arms["B"]

    def both(label: str, fn, digits: int = 3) -> list[str]:
        return [label, _f(fn(a), digits), _f(fn(b), digits)]

    rows = [both("outcomes scored", lambda m: m["n"]), both("overall coverage of the 80% range", lambda m: m["coverage"])]
    for w in sorted(set(a["coverage_by_wing"]) | set(b["coverage_by_wing"])):
        def cell(m, w=w):
            v = m["coverage_by_wing"].get(w)
            return "-" if v is None else f"{v['coverage']:.3f} (n={v['n']})"
        rows.append([f"coverage, {w}", cell(a), cell(b)])
    rows += [both("worst-wing coverage", lambda m: m["worst_wing_coverage"]),
             both("MAE of the headline estimate (min)", lambda m: m["mae"], 2),
             both("MAE of the shown median (min)", lambda m: m["mae_median"], 2),
             both("Wbar = mean(high - median) (min)", lambda m: m["wbar"], 2)]
    focus = a.get("focus")
    if focus:
        rows.append([f"first-{sr.FIRST_N} coverage, {focus['unit']} (n={focus['first20_n']})",
                     _f(a["focus"]["first20_coverage"]), _f(b["focus"]["first20_coverage"])])
    for w in sorted(a["offset"]["mean_last20_by_wing"]):
        rows.append(both(f"mean log offset, {w}, last {sr.LAST_N}", lambda m, w=w: m["offset"]["mean_last20_by_wing"].get(w)))
    if key == "S3'":
        rows.append(both("peak |log offset| of New Wing during surge", lambda m: m["offset"]["new_wing_peak_abs_surge"], 4))
        rows.append(both(f"mean |log offset| of New Wing, last {sr.LAST_N} recovery outcomes",
                         lambda m: m["offset"]["new_wing_mean_abs_last20_recovery"], 4))
    if key == "S5'":
        rows.append(both(f"site-new first-{sr.FIRST_N} coverage", lambda m: m["site_new"]["first20_coverage"]))
        rows.append([f"established New-Wing rows, same span (B n={b['site_new']['comparator_n']})",
                     _f(a["site_new"]["comparator_established_new_wing"]), _f(b["site_new"]["comparator_established_new_wing"])])
    if key == "S6'":
        rows.append(["largest |total_offset_move| over all feedbacks", "-", _f(b["moves"]["max_abs_total_offset_move"], 6)])
        for name in sorted(b["probe_log_ratio"]["by_probe"]):
            rows.append([f"largest |log ratio| of the headline, probe {name}",
                         _f(a["probe_log_ratio"]["by_probe"][name]["max_abs_log_ratio"], 4),
                         _f(b["probe_log_ratio"]["by_probe"][name]["max_abs_log_ratio"], 4)])
    rows.append(both("share of requests outside the training range", lambda m: m["share_out_of_support"]))
    return rows


def _criterion_numbers(key: str, c: Mapping) -> str:
    if key == "1":
        return "; ".join(f"{s} {_f(v['coverage_b'], 4)}{'' if v['pass'] else ' OUT'}" for s, v in c["per_scenario"].items())
    if key == "2":
        return "; ".join(f"{s} A {_f(v['worst_wing_a'], 4)} B {_f(v['worst_wing_b'], 4)} (needs {_f(v['required_b'], 4)} and 0.70)"
                         f"{'' if v['pass'] else ' FAIL'}" for s, v in c["per_scenario"].items())
    if key == "3a":
        return "; ".join(f"{s} A {_f(v['median_mae_a'], 3)} B {_f(v['median_mae_b'], 3)} ratio {_f(v['ratio'], 4)}"
                         f"{'' if v['pass'] else ' FAIL'}" for s, v in c["per_scenario"].items())
    if key == "3b":
        return "; ".join(f"{s} A {_f(v['mae_a'], 3)} B {_f(v['mae_b'], 3)} Wbar A {_f(v['wbar_a'], 3)} B {_f(v['wbar_b'], 3)} "
                         f"adjusted B {_f(v['adjusted_mae_b'], 3)} limit {_f(v['limit'], 3)} adjusted ratio "
                         f"{_f(v['ratio_adjusted'], 4)} (raw {_f(v['ratio_raw'], 4)}){'' if v['pass'] else ' FAIL'}"
                         for s, v in c["per_scenario"].items())
    if key == "4a":
        return (f"max |total_offset_move| of B {_f(c['max_abs_total_offset_move_b'], 7)} vs B = {_f(c['bound_B'], 7)} "
                f"(+1e-9)" + (f"; {c['note']}" if c.get("note") else ""))
    if key == "4b":
        return (f"max |log ratio| over probes and feedbacks {_f(c['max_abs_log_ratio_b'], 6)} vs 1.25 B = "
                f"{_f(c['limit_1_25_B'], 7)} (relative {_f(c['relative_equivalent'], 4)})"
                + (f"; {c['note']}" if c.get("note") else ""))
    if key == "5":
        return (f"site-new first-{sr.FIRST_N} {_f(c['first20_site_new_b'], 4)} (n={c['n_first20']}) vs established New-Wing "
                f"{_f(c['comparator_established_new_wing_b'], 4)} (n={c['n_comparator']}) minus 0.10"
                + (f"; {c['note']}" if c.get("note") else ""))
    return (f"mean |log offset| last 20 recovery {_f(c['mean_abs_offset_last20_recovery_b'], 4)} vs 0.5 x peak "
            f"{_f(c['peak_abs_offset_surge_b'], 4)}" + (f"; {c['note']}" if c.get("note") else ""))


def render_markdown(payload: Mapping) -> str:
    meta, scenarios, criteria = payload["meta"], payload["scenarios"], payload["criteria"]
    const = meta["constants"]
    lines = ["# V4-4 gating stress replay: arm A (hierarchy off) against arm B (hierarchy on)", "",
             f"Mode: **{meta['mode']}**. {meta['scenario_note']} These numbers describe how the method behaves on constructed "
             "or replayed streams; they say nothing about how any real clinic will behave.", "",
             f"Protocol: `{meta['protocol']['file']}`, sha256 `{meta['protocol']['sha256']}` (registered: "
             f"`{meta['protocol']['registered_sha256']}`, match: {meta['protocol']['matches_registered']}). Frozen constants: "
             f"`{meta['hierarchy_r']['file']}` sha256 `{meta['hierarchy_r']['sha256']}`, r {const['r']}, sigma {const['sigma']}, "
             f"c {const['c']}, kappa_s {const['kappa_s']}. Move bound B = k(1) c sigma = {const['bound_B']:.7f} "
             f"(k(1) = {const['k1']:.7f}); 1.25 B = {const['probe_limit_1_25_B']:.7f}.", "",
             "A = V4 as it is today. B = hierarchy on. Both arms replay the same rows; feedback arrives "
             f"{const['feedback_delay_rows']} rows after its prediction. Synthetic seed {meta['seeds']['synth_seed']}, model "
             f"random_state {meta['seeds']['model_random_state_synth']}. Each scenario and arm ran in its own process "
             f"({meta['workers']} workers) with its own temporary SQLite store.", "",
             "## Decision", "", f"**{criteria['decision']}**", ""]
    if criteria["failed"]:
        lines += ["Failed gates (stated as they are, not rounded up): " + ", ".join(f"({k})" for k in criteria["failed"]) + ". "
                  "A criterion failure is final: nothing was retuned and the run is not repeated.", ""]
    else:
        lines += ["All eight gates (1, 2, 3a, 3b, 4a, 4b, 5, 6) passed in this run.", ""]
    if not meta["seeds"]["is_registered_seed"] or meta["mode"] != "gating":
        lines += [f"NOTE: this is a {meta['mode']} run, or it does not use the registered seed {meta['seeds']['registered_synth_seed']}: "
                  "it is not the gating result.", ""]
    lines += ["## Criteria result for B", ""]
    lines += _table(["#", "Criterion", "Result", "Numbers"],
                    [[k, CRITERIA_TEXT[k], f"**{criteria[k]['result']}**", _criterion_numbers(k, criteria[k])]
                     for k in CRITERIA_ORDER])
    lines += ["", "Boundaries count as met (a 1e-9 slack covers float rounding; 4a is B + 1e-9). Coverage is the share of "
              "outcomes inside the SHOWN range; MAE is of the shown (rounded to 0.1) estimate and median; the worst wing is the "
              "lowest coverage among the wings present, with no minimum count.", ""]
    s4a = {k: scenarios[k]["arms"]["B"]["moves"]["max_abs_total_offset_move"] for k in GATING}
    lines += ["Largest |total_offset_move| of B in every gating scenario (4a is gated on S6' only; the others are shown for "
              "information): " + "; ".join(f"{k} {_f(v, 7)}" for k, v in s4a.items()) + ".", "",
              "## Per scenario: A against B (gating scenarios)", ""]
    for key in GATING:
        block = scenarios[key]
        lines += [f"### {key}: {block['description']}", "", f"Rows replayed: {block['n_rows']}.", ""]
        lines += _table(["metric", "A (hierarchy off)", "B (hierarchy on)"], _scenario_rows(block["arms"], key))
        lines.append("")
    lines += ["## Report only: July real-schema regression checks (NOT gating)", "",
              "These two V4-3 scenarios were used to design the fix, so they cannot gate. They are shown only to see that "
              "nothing regressed. No verdict is drawn from them.", ""]
    for key in REPORT_ONLY:
        block = scenarios[key]
        lines += [f"### {key}: {block['description']}", "", f"Rows replayed: {block['n_rows']}.", ""]
        lines += _table(["metric", "A (hierarchy off)", "B (hierarchy on)"], _scenario_rows(block["arms"], key))
        lines.append("")
    det = meta.get("determinism_check")
    lines += ["## Judgement calls and limits", "",
              "- One synthetic model (baseline months 1-5, calibration month 6, 20 rows per day) serves S1', S2'-S5' and S7'; "
              "S1' differs only in its replay density (5 rows per day). S6' has its own model (months 1-4, calibration month 5) "
              "so that the replayed baseline month 6 is neither training nor calibration data.",
              "- The July regression models are the V4-3 models (config seed 42); the synthetic models use random_state 43.",
              "- S5' new-site rows: positions 32, 35, 38, ... (every third row after the first 30), no random numbers.",
              "- Wbar uses the shown median and the shown upper end of the range. 4a is gated on S6' only.",
              "- The explanation (drivers) step is skipped for speed, as in V4-3; it does not enter the range or the estimate.",
              "- Coverage values on small counts move in steps of 1/n; read the n next to each number.",
              f"- {meta['determinism_note']}." + (f" Smoke determinism check: {'identical' if det['identical'] else 'DIFFERENT'}."
                                                 if det else ""),
              "- By design the B side buys worst-wing coverage where A fails at a cost of roughly 2 to 5 percent in headline "
              "MAE. If point accuracy matters more than honest ranges, the flag should stay off.", "",
              f"Seeds and versions: see `{RESULTS_JSON}` (meta). Runtime {meta['runtime_seconds']} s.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help=f"output folder (default {DEFAULT_OUT}; a temp folder with --smoke)")
    parser.add_argument("--smoke", action="store_true", help="tiny sizes, temp folder; only checks that the harness runs")
    parser.add_argument("--seed", type=int, default=REGISTERED_SEED, help="synthetic data seed (the gating run uses 20261204)")
    parser.add_argument("--workers", type=int, default=4, help="worker processes (the numbers do not depend on it)")
    args = parser.parse_args(argv)
    root = project_root()
    gate = start_gate(root, args.smoke, AMENDMENT_FILE, AMENDMENT_SHA256)
    print(f"protocol file: {gate['path']}\n  sha256 found:      {gate['sha256']}\n  sha256 registered: {gate['expected']}")
    if not gate["ok"]:
        print(f"REFUSING TO RUN: {gate['reason']}", file=sys.stderr)
        return 3
    real_out = (root / DEFAULT_OUT).resolve()
    if args.smoke:
        out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="opd-stress-v44-smoke-"))
        if out.resolve() == real_out:
            print("--smoke must not write to the real output folder", file=sys.stderr)
            return 2
    else:
        out = Path(args.out) if args.out else root / DEFAULT_OUT
        if not out.is_absolute():
            out = root / out
        if (out / RESULTS_JSON).exists():
            print(f"{out / RESULTS_JSON} already exists: the gating run is executed once; remove it deliberately to rerun",
                  file=sys.stderr)
            return 5
    payload = run(out, gate, smoke=args.smoke, seed=args.seed, workers=args.workers)
    print(f"determinism note: {payload['meta']['determinism_note']}")
    print(json.dumps({"out": str(out), "mode": payload["meta"]["mode"], "runtime_seconds": payload["meta"]["runtime_seconds"],
                      "criteria": {k: payload["criteria"][k]["result"] for k in CRITERIA_ORDER},
                      "decision": payload["criteria"]["decision"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
