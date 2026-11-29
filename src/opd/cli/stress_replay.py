"""Stress replay of the V4 serving path: arm A (hierarchy off) against arm B (hierarchy on), Amendment V4-3.

    python -m opd.cli.stress_replay [--out results/v4/stress] [--smoke]

Runs IN-PROCESS (no HTTP): per scenario and arm a V4-profile ``ServingPipeline`` on a private temporary SQLite store, with a
simulated clock (feedback for row i is sent 5 rows later; the clock is set so the V4 feedback checks pass). Both arms replay
the SAME rows. Arm A = ``hierarchy.enabled`` false (V4 as it is today); arm B = true, ``r`` and ``sigma`` read from
``results/v4/hierarchy_r.json`` as they are, ``kappa_s`` 25 and ``c`` 3. REPORT-ONLY arms B_low / B_high halve / double
``c`` and ``kappa_s`` (c 1.5 / kappa_s 12.5 and c 6 / kappa_s 50; the margin cap q_max = c * sigma moves with c). They are
never used to judge a criterion. Nothing is retuned: every constant comes from config/v4 and the frozen json.

SYNTHETIC OR REPLAYED SCENARIOS, NOT A REAL CLINIC. S1 and S5 and S6 replay the project's labelled data, S2-S4 and S7 use the
generator in ``config/synth.yaml``. They test the method; they say nothing about a real hospital.

Scenarios (the same rows for both arms; seeds are fixed and printed):
  S1  July surge on the real-schema labelled data like cli/simulate.py (trained Jan-May, calibrated June, replay July).
  S2  models trained on the synthetic baseline regime (months 1-5 train, month 6 calibration), replay of 'surge' (7-8).
  S3  the same models; 'surge' (7-8) THEN 'recovery' (9-10) as one continuous stream; reported on the recovery part.
  S4  the same models; 'new_shock' (months 11-12).
  S5  S1 rows; from row 40 on every second row (rows 41, 43, ...) comes from the brand-new site 'site-new', the rest from the
      established default site.
  S6  S1-style rows from the CALIBRATION month (June, stable); the first five feedbacks are forced to 0 minutes (valid per
      the API range) on an empty database. The coverage and MAE of S6 are scored against the TRUE waits.
  S7  as S2 with the New Wing outcome noise doubled (the generator's noise_sd for New Wing in 'surge' x2, i.e. the deviation
      of the wait from the generator's mean doubled for New Wing only).

PRE-DECLARED OPERATIONALISATION OF THE SIX CRITERIA (fixed before any real run; B must meet all six):
  (1) overall coverage of B in [0.75, 0.88] in every scenario;
  (2) worst-wing coverage of B >= A + 0.10 in S1 and S2, and >= 0.70 in every scenario;
  (3) MAE of B <= 1.05 * MAE of A in every scenario;
  (4) S6: the largest relative single-feedback move of the HEADLINE ESTIMATE of the probe is <= 10% for B;
  (5) S5: B's first-20 coverage for site-new >= (B's coverage of the established site's New-Wing rows over the same rows) - 0.10;
  (6) S3: the mean |log offset| of New Wing over the last 20 recovery outcomes <= 0.5 * the peak |log offset| during surge.
Each criterion yields PASS or FAIL plus the numbers. Details of the measurement (all fixed here, before the run):
  - coverage = share of outcomes inside the SHOWN range (low and high as returned, rounded to 0.1); MAE is of the shown
    headline estimate; wing = the request's wing; "worst wing" = the lowest coverage among the wings present in the part
    of the replay that is scored (no minimum count).
  - the scored part is the whole replay, except S3 where it is the recovery part only.
  - (4) the probe is the request of the first S6 row; after each feedback (and once before the first) the probe is predicted
    and its UNROUNDED headline estimate is read from the log; a move is |e_t - e_{t-1}| / e_{t-1}. The criterion takes the
    maximum over EVERY feedback of the S6 replay. (Report-only: the maximum over the first five forced feedbacks, and the
    same measure for one probe per wing.)
  - (5) "the same rows" = the replay positions from the first to the last of the first 20 site-new rows; the comparator is
    B's coverage of the established-site rows with wing New Wing inside that span. The number of those rows is reported; if
    there are none the criterion is FAIL (cannot be shown). Report-only: the coverage of ALL established rows in the span.
  - (6) the log offset is the TOTAL log offset the pipeline logged at prediction time (the sum over the levels for B). The
    peak is the maximum |log offset| over New Wing predictions of the surge part; the mean is over the last 20 New Wing
    predictions of the recovery part.
  - tolerance: boundaries count as met (a comparison uses a 1e-9 slack so exact boundary values are not lost to rounding).
Other metrics (report only): coverage per wing and per unit (wing|department), the first-20 coverage of the new or shifted unit
(S1, S2, S7, S3: New Wing; S4: Paediatrics; S5: site-new), the number of outcomes until the rolling-30 coverage is first >= 0.75
(and, report-only, from when it stays >= 0.75 to the end), the mean log offset by wing over the last 20 outcomes, and for S3
the peak during surge.

Judgement calls are listed in the md output. Run-once rule: the real run is executed once after the smoke run and the tests.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import opd
from opd.cli.benchmark import configure_from_champion
from opd.cli.simulate import FEEDBACK_DELAY_ROWS, build_models
from opd.config import load_config, project_root
from opd.data.synthetic import generate_clean, load_synth_config
from opd.evaluation.backtest import ProtocolError, prepare_frame
from opd.serving.pipeline import ServingPipeline
from opd.serving.store import Store

HIERARCHY_R_FILE = "results/v4/hierarchy_r.json"
DEFAULT_OUT = "results/v4/stress"
RESULTS_JSON, RESULTS_MD = "stress_results.json", "STRESS_RESULTS.md"

COVERAGE_BAND = (0.75, 0.88)
WORST_WING_GAIN, WORST_WING_FLOOR = 0.10, 0.70
MAE_RATIO = 1.05
MAX_RELATIVE_MOVE = 0.10
SITE_NEW_SLACK = 0.10
OFFSET_DECAY_RATIO = 0.5
ROLLING_WINDOW, ROLLING_TARGET = 30, 0.75
FIRST_N = 20
LAST_N = 20
EPS = 1e-9                      # slack on every pass/fail comparison so exact boundary values are met, not lost to rounding

NEW_SITE, NEW_SITE_START, FORCED_ZERO_FEEDBACKS = "site-new", 40, 5
DEFAULT_SITE = "default"
BODY_FIELDS = ("patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min", "lab_tests_pending", "distance_km",
               "department", "wing")
INT_FIELDS = ("patients_ahead", "doctors_on_duty", "arrival_hour", "lab_tests_pending")
SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
REPORT_ONLY_SCENARIOS = ("S1", "S2", "S4")           # B_low / B_high only here when the whole run would be too slow
SMOKE_ROWS = 60
SYNTH_TRAIN_MONTHS, SYNTH_CALIBRATION_MONTH = 5, 6    # months 1-5 train, month 6 calibration (simulate's Jan-May / June)
S1_TRAIN_THROUGH = 5                                  # as cli/simulate.py: train Jan-May, calibrate June, replay July
SYNTH_SMOKE_ROWS_PER_DAY = 6
REAL_CAPS: dict[str, int | None] = {s: None for s in SCENARIOS}     # None = the whole stretch (no thinning)


# ------------------------------------------------------------------------------------------------ metric helpers (pure)
def coverage(low, high, actual) -> float:
    """Share of outcomes inside [low, high] (both ends included)."""
    low, high, actual = (np.asarray(v, dtype=float) for v in (low, high, actual))
    return float(np.mean((actual >= low) & (actual <= high)))


def mean_abs_error(estimate, actual) -> float:
    return float(np.mean(np.abs(np.asarray(estimate, dtype=float) - np.asarray(actual, dtype=float))))


def first_n_coverage(hits, mask, n: int = FIRST_N) -> tuple[float | None, int]:
    """Coverage over the first ``n`` rows where ``mask`` is true, and how many rows that was (None when there are none)."""
    hits, mask = np.asarray(hits, dtype=float), np.asarray(mask, dtype=bool)
    chosen = np.flatnonzero(mask)[:n]
    if len(chosen) == 0:
        return None, 0
    return float(hits[chosen].mean()), int(len(chosen))


def outcomes_until_rolling(hits, window: int = ROLLING_WINDOW, target: float = ROLLING_TARGET) -> int | None:
    """The number of outcomes seen when the rolling ``window``-outcome coverage is FIRST >= ``target`` (a full window is
    needed, so the smallest possible answer is ``window``); None when it never is."""
    hits = np.asarray(hits, dtype=float)
    for k in range(window, len(hits) + 1):
        if hits[k - window:k].mean() >= target - EPS:
            return k
    return None


def outcomes_until_rolling_sustained(hits, window: int = ROLLING_WINDOW, target: float = ROLLING_TARGET) -> int | None:
    """Report-only: the smallest number of outcomes from which the rolling coverage is >= ``target`` at EVERY later point
    (None when the last window is below it or there are fewer than ``window`` outcomes)."""
    hits = np.asarray(hits, dtype=float)
    if len(hits) < window:
        return None
    ok = [hits[k - window:k].mean() >= target - EPS for k in range(window, len(hits) + 1)]
    if not ok[-1]:
        return None
    start = len(ok) - 1
    while start > 0 and ok[start - 1]:
        start -= 1
    return window + start


def largest_relative_move(series: Sequence[float]) -> float | None:
    """max over t of |x_t - x_{t-1}| / |x_{t-1}| (None for fewer than two values; inf if a zero is followed by a change)."""
    values = [float(v) for v in series]
    moves = []
    for before, after in zip(values, values[1:], strict=False):
        if before == 0.0:
            moves.append(0.0 if after == 0.0 else math.inf)
        else:
            moves.append(abs(after - before) / abs(before))
    return max(moves) if moves else None


def mean_of_last(values: Sequence[float], n: int = LAST_N) -> float | None:
    values = [float(v) for v in values][-n:]
    return float(np.mean(values)) if values else None


# ------------------------------------------------------------------------------------------------ criteria (pure)
def _verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def criterion_1(coverage_b: Mapping[str, float]) -> dict:
    """(1) overall coverage of B in [0.75, 0.88] in every scenario."""
    low, high = COVERAGE_BAND
    rows = {s: {"coverage_b": c, "pass": low - EPS <= c <= high + EPS} for s, c in coverage_b.items()}
    passed = all(r["pass"] for r in rows.values())
    return {"id": 1, "result": _verdict(passed), "pass": passed, "per_scenario": rows}


def criterion_2(worst_a: Mapping[str, float], worst_b: Mapping[str, float]) -> dict:
    """(2) worst-wing coverage of B >= A + 0.10 in S1 and S2, and >= 0.70 in every scenario."""
    rows = {}
    for s, b in worst_b.items():
        a = worst_a.get(s)
        gain_needed = s in ("S1", "S2")
        gain_ok = (b >= a + WORST_WING_GAIN - EPS) if (gain_needed and a is not None) else True
        floor_ok = b >= WORST_WING_FLOOR - EPS
        rows[s] = {"worst_wing_a": a, "worst_wing_b": b, "gain_required": gain_needed, "gain_ok": gain_ok,
                   "floor_ok": floor_ok, "pass": gain_ok and floor_ok}
    passed = all(r["pass"] for r in rows.values())
    return {"id": 2, "result": _verdict(passed), "pass": passed, "per_scenario": rows}


def criterion_3(mae_a: Mapping[str, float], mae_b: Mapping[str, float]) -> dict:
    """(3) MAE of B <= 1.05 * MAE of A in every scenario."""
    rows = {s: {"mae_a": mae_a[s], "mae_b": b, "ratio": (b / mae_a[s]) if mae_a[s] else None,
                "pass": b <= MAE_RATIO * mae_a[s] + EPS} for s, b in mae_b.items()}
    passed = all(r["pass"] for r in rows.values())
    return {"id": 3, "result": _verdict(passed), "pass": passed, "per_scenario": rows}


def criterion_4(largest_move_b: float | None) -> dict:
    """(4) S6: the largest relative single-feedback move of the headline estimate of the probe is <= 10% for B."""
    passed = largest_move_b is not None and largest_move_b <= MAX_RELATIVE_MOVE + EPS
    return {"id": 4, "result": _verdict(passed), "pass": passed, "largest_relative_move_b": largest_move_b}


def criterion_5(first20_new_site: float | None, comparator: float | None, n_first: int = 0, n_comparator: int = 0) -> dict:
    """(5) S5: B's first-20 coverage for site-new >= (B's coverage of the established site's New-Wing rows over the same
    rows) - 0.10. FAIL when either side cannot be computed."""
    computable = first20_new_site is not None and comparator is not None
    passed = bool(computable and first20_new_site >= comparator - SITE_NEW_SLACK - EPS)
    return {"id": 5, "result": _verdict(passed), "pass": passed, "first20_site_new_b": first20_new_site,
            "n_first20": n_first, "comparator_established_new_wing_b": comparator, "n_comparator": n_comparator,
            "note": None if computable else "cannot be computed (no rows on one side): counted as FAIL"}


def criterion_6(mean_abs_offset_last20: float | None, peak_abs_offset: float | None) -> dict:
    """(6) S3: mean |log offset| of New Wing over the last 20 recovery outcomes <= 0.5 * the peak |log offset| in surge."""
    computable = mean_abs_offset_last20 is not None and peak_abs_offset is not None
    passed = bool(computable and mean_abs_offset_last20 <= OFFSET_DECAY_RATIO * peak_abs_offset + EPS)
    return {"id": 6, "result": _verdict(passed), "pass": passed, "mean_abs_offset_last20_recovery_b": mean_abs_offset_last20,
            "peak_abs_offset_surge_b": peak_abs_offset,
            "note": None if computable else "cannot be computed (no New Wing rows): counted as FAIL"}


CRITERIA_TEXT = {
    1: "overall coverage of B in [0.75, 0.88] in every scenario",
    2: "worst-wing coverage of B >= A + 0.10 in S1 and S2, and >= 0.70 in every scenario",
    3: "MAE of B <= 1.05 * MAE of A in every scenario",
    4: "S6: the largest relative single-feedback move of the headline estimate of the probe is <= 10% for B",
    5: ("S5: B's first-20 coverage for site-new >= (B's coverage of the established site's New-Wing rows over the same "
        "rows) - 0.10"),
    6: ("S3: the mean |log offset| of New Wing over the last 20 recovery outcomes <= 0.5 * the peak |log offset| "
        "during surge"),
}


def evaluate_criteria(results: Mapping[str, Mapping[str, dict]]) -> dict:
    """All six criteria from ``results[scenario][arm]`` metrics (arms 'A' and 'B' only are read)."""
    scored = [s for s in SCENARIOS if s in results]
    cov_b = {s: results[s]["B"]["coverage"] for s in scored}
    worst_a = {s: results[s]["A"]["worst_wing_coverage"] for s in scored}
    worst_b = {s: results[s]["B"]["worst_wing_coverage"] for s in scored}
    mae_a = {s: results[s]["A"]["mae"] for s in scored}
    mae_b = {s: results[s]["B"]["mae"] for s in scored}
    s5, s6, s3 = (results.get(k, {}).get("B", {}) for k in ("S5", "S6", "S3"))
    five = s5.get("site_new", {})
    out = {
        "1": criterion_1(cov_b), "2": criterion_2(worst_a, worst_b), "3": criterion_3(mae_a, mae_b),
        "4": criterion_4(s6.get("probe", {}).get("largest_relative_move")),
        "5": criterion_5(five.get("first20_coverage"), five.get("comparator_established_new_wing"),
                         five.get("first20_n", 0), five.get("comparator_n", 0)),
        "6": criterion_6(s3.get("offset", {}).get("new_wing_mean_abs_last20_recovery"),
                         s3.get("offset", {}).get("new_wing_peak_abs_surge")),
    }
    for key, text in CRITERIA_TEXT.items():
        out[str(key)]["text"] = text
    out["all_pass"] = all(out[str(i)]["pass"] for i in range(1, 7))
    return out


# ------------------------------------------------------------------------------------------------ data and scenarios
@dataclass
class Spec:
    name: str
    description: str
    model: str                          # "real" or "synth": which trained model directory serves it
    rows: pd.DataFrame                  # columns: body (dict), actual, sent, wing, department, site, part
    scored_part: str | None = None      # the part of the replay that counts (None = all rows)
    focus: tuple[str, str, str] | None = None     # (label, column, value): the new or shifted unit
    probes: dict[str, dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def make_body(row: pd.Series, site: str | None = None) -> dict:
    body = {}
    for name in BODY_FIELDS:
        value = row[name]
        if name in INT_FIELDS and not pd.isna(value):
            value = int(round(float(value)))
        elif name in ("avg_consult_min", "distance_km") or name in INT_FIELDS:
            value = float(value)
        body[name] = value
    body["visit_date"] = str(row["date"])
    if site is not None:
        body["site"] = site
    return body


def cap_rows(frame: pd.DataFrame, cap: int | None) -> pd.DataFrame:
    """At most ``cap`` rows, evenly spaced in time order (deterministic, no random numbers); None keeps all."""
    if cap is None or len(frame) <= cap:
        return frame.reset_index(drop=True)
    index = np.unique(np.linspace(0, len(frame) - 1, cap).round().astype(int))
    return frame.iloc[index].reset_index(drop=True)


def rows_frame(frame: pd.DataFrame, part: str = "all", site: str | None = None) -> pd.DataFrame:
    return pd.DataFrame({
        "body": [make_body(r, site) for _, r in frame.iterrows()], "actual": frame["wait_min"].astype(float).to_numpy(),
        "sent": frame["wait_min"].astype(float).to_numpy(), "wing": frame["wing"].to_numpy(),
        "department": frame["department"].to_numpy(), "site": site or DEFAULT_SITE, "part": part})


def real_month(frame: pd.DataFrame, month: int, final_test_month: int) -> pd.DataFrame:
    if month >= final_test_month:
        raise ProtocolError(f"the stress replay may not read month {month}: it is reserved for the final test")
    data = prepare_frame(frame)
    return data[data["_month"] == month].reset_index(drop=True)


def build_specs(real_frame: pd.DataFrame, synth_frames: Mapping[str, pd.DataFrame], cfg: dict,
                caps: Mapping[str, int | None], smoke: bool) -> dict[str, Spec]:
    """The seven scenarios, built once so both arms replay identical rows. ``synth_frames`` has the generator's full year
    ('base') and the same year with New Wing surge noise doubled ('noisy')."""
    final_month = cfg["evaluation"]["final_test_month"]
    july = cap_rows(real_month(real_frame, S1_TRAIN_THROUGH + 2, final_month), caps["S1"])
    june = cap_rows(real_month(real_frame, S1_TRAIN_THROUGH + 1, final_month), caps["S6"])
    specs: dict[str, Spec] = {}
    specs["S1"] = Spec("S1", "July surge, real-schema labelled data (trained Jan-May, calibrated June)", "real",
                       rows_frame(july), focus=("New Wing", "wing", "New Wing"))

    def synth_part(frame: pd.DataFrame, months: Sequence[int], cap: int | None) -> pd.DataFrame:
        month = pd.to_datetime(frame["date"]).dt.month
        return cap_rows(frame[month.isin(list(months))].reset_index(drop=True), cap)

    base, noisy = synth_frames["base"], synth_frames["noisy"]
    specs["S2"] = Spec("S2", "synthetic 'surge' months 7-8 on a model trained on the baseline regime", "synth",
                       rows_frame(synth_part(base, (7, 8), caps["S2"])), focus=("New Wing", "wing", "New Wing"))
    half = None if caps["S3"] is None else max(caps["S3"] // 2, 1)
    surge, recovery = synth_part(base, (7, 8), half), synth_part(base, (9, 10), half)
    specs["S3"] = Spec("S3", "synthetic 'surge' (7-8) THEN 'recovery' (9-10) as one stream; scored on the recovery part",
                       "synth", pd.concat([rows_frame(surge, "surge"), rows_frame(recovery, "recovery")], ignore_index=True),
                       scored_part="recovery", focus=("New Wing", "wing", "New Wing"))
    specs["S4"] = Spec("S4", "synthetic 'new_shock' months 11-12 (Paediatrics +14 in every wing)", "synth",
                       rows_frame(synth_part(base, (11, 12), caps["S4"])), focus=("Paediatrics", "department", "Paediatrics"))
    s5_rows = rows_frame(july)
    start = min(NEW_SITE_START, len(s5_rows))
    s5_rows["site"] = [NEW_SITE if i >= start and (i - start) % 2 == 1 else DEFAULT_SITE for i in range(len(s5_rows))]
    s5_rows["body"] = [{**b, "site": s} for b, s in zip(s5_rows["body"], s5_rows["site"], strict=True)]
    specs["S5"] = Spec("S5", "S1 rows with a brand-new site 'site-new' on every second row after the first 40", "real",
                       s5_rows, focus=("site-new", "site", NEW_SITE))
    s6_rows = rows_frame(june)
    s6_rows.loc[s6_rows.index[:FORCED_ZERO_FEEDBACKS], "sent"] = 0.0
    probe_body = s6_rows["body"].iloc[0]
    probes = {"primary": probe_body}
    for wing in ("Old Wing", "New Wing", "Annexe"):
        match = s6_rows[s6_rows["wing"] == wing]
        if len(match):
            probes[f"wing:{wing}"] = match["body"].iloc[0]
    specs["S6"] = Spec("S6", "stable calibration-month (June) rows, the first five feedbacks forced to 0 minutes", "real",
                       s6_rows, probes=probes)
    specs["S7"] = Spec("S7", "as S2 with the New Wing outcome noise doubled (surge noise_sd 8.0 -> 16.0)", "synth",
                       rows_frame(synth_part(noisy, (7, 8), caps["S2"])), focus=("New Wing", "wing", "New Wing"))
    return specs


def synth_frames(smoke: bool) -> tuple[dict[str, pd.DataFrame], dict]:
    cfg = load_synth_config()
    if smoke:
        cfg["rows_per_day"] = SYNTH_SMOKE_ROWS_PER_DAY
    noisy_cfg = copy.deepcopy(cfg)
    for regime in noisy_cfg["regimes"]:
        if regime["name"] == "surge":
            regime["noise_sd"]["New Wing"] = 2.0 * regime["noise_sd"]["New Wing"]
    frames = {"base": generate_clean(cfg), "noisy": generate_clean(noisy_cfg)}
    return frames, {"synth_seed": cfg["seed"], "synth_rows_per_day": cfg["rows_per_day"],
                    "surge_new_wing_noise_sd_base": 8.0, "surge_new_wing_noise_sd_s7": 16.0}


# ------------------------------------------------------------------------------------------------ arms and pipelines
def arm_settings(frozen: Mapping[str, float]) -> dict[str, dict]:
    """A = hierarchy off; B = on with the declared kappa_s and c; B_low / B_high halve / double both (report only)."""
    kappa_s, clip_c = float(frozen["kappa_s"]), float(frozen["c"])
    return {"A": {"enabled": False},
            "B": {"enabled": True, "kappa_s": kappa_s, "clip_c": clip_c},
            "B_low": {"enabled": True, "kappa_s": kappa_s / 2.0, "clip_c": clip_c / 2.0},
            "B_high": {"enabled": True, "kappa_s": kappa_s * 2.0, "clip_c": clip_c * 2.0}}


def make_pipeline(model_dir: Path, store: Store, setting: Mapping, r_file: Path) -> ServingPipeline:
    cfg = load_config(profile="v4")
    pipe = ServingPipeline(cfg, store, model_dir)
    pipe.v4_cfg = copy.deepcopy(pipe.v4_cfg)
    block = {**pipe.v4_cfg.get("hierarchy", {}), "enabled": bool(setting["enabled"]), "r_file": str(r_file)}
    if setting["enabled"]:
        block.update(kappa_s=setting["kappa_s"], clip_c=setting["clip_c"])
    pipe.v4_cfg["hierarchy"] = block
    pipe.load()
    if pipe.hier["enabled"] != bool(setting["enabled"]):
        raise RuntimeError(f"hierarchy did not load as requested ({setting}); check {r_file}")
    if pipe.shrinkage_r <= 0.0 and not setting["enabled"]:
        raise RuntimeError("arm A expects the V4 unit offsets (shrinkage r) to be on, as in V4 today")
    pipe._drivers = lambda *args, **kwargs: ([], None)       # the explanation list does not enter the range or the estimate
    return pipe


def replay(pipe: ServingPipeline, spec: Spec, tag: str) -> tuple[pd.DataFrame, dict]:
    """Replay the rows in order; the feedback of row j is sent when row j + FEEDBACK_DELAY_ROWS is about to be asked. The
    simulated clock is set to the prediction time + the reported wait, so the V4 checks (age >= 0, wait <= elapsed +
    tolerance, age <= 24 h) hold. For S6 the probes are predicted before the first feedback and after every feedback."""
    store = pipe.store
    out: list[dict] = []
    pending: deque[tuple[int, str, float, datetime]] = deque()
    probe_series: dict[str, list[float]] = {name: [] for name in spec.probes}
    counter = [0]

    def probe() -> None:
        for name, body in spec.probes.items():
            counter[0] += 1
            request_id = f"{tag}-probe-{counter[0]:06d}"
            pipe.predict(body, request_id)
            probe_series[name].append(float(store.get_prediction(request_id)["estimate"]))

    def release(upto: int) -> None:
        while pending and pending[0][0] <= upto:
            _, request_id, sent, asked = pending.popleft()
            pipe.clock = lambda moment=asked + timedelta(minutes=sent): moment
            pipe.feedback(request_id, sent)
            if spec.probes:
                probe()

    if spec.probes:
        probe()
    for i, row in enumerate(spec.rows.itertuples(index=False)):
        release(i - FEEDBACK_DELAY_ROWS)
        request_id = f"{tag}-{i:06d}"
        shown = pipe.predict(row.body, request_id)
        asked = datetime.now(UTC)
        record = store.get_prediction(request_id)
        offset = json.loads(record["inputs"])["v4_output"]["offset"]
        median = shown["median"]
        out.append({"i": i, "part": row.part, "wing": row.wing, "department": row.department, "site": row.site,
                    "actual": row.actual, "estimate": shown["estimate"], "low": shown["range"]["low"],
                    "high": shown["range"]["high"], "median": median, "log_offset": float(offset["log_offset"]),
                    "median_log_shift": float(np.log((median + 1.0) / (record["p50_raw"] + 1.0))),
                    "out_of_support": bool((offset.get("hier") or {}).get("out_of_support", False))})
        pending.append((i, request_id, float(row.sent), asked))
    release(len(spec.rows))
    return pd.DataFrame(out), probe_series


# ------------------------------------------------------------------------------------------------ metrics of one run
def _offset_summary(frame: pd.DataFrame, spec: Spec) -> dict:
    by_wing = {w: mean_of_last(g["log_offset"].tolist()) for w, g in frame.groupby("wing")}
    by_wing_shift = {w: mean_of_last(g["median_log_shift"].tolist()) for w, g in frame.groupby("wing")}
    summary: dict = {"mean_last20_by_wing": by_wing, "mean_median_log_shift_last20_by_wing": by_wing_shift}
    if spec.name == "S3":
        new_wing = frame[frame["wing"] == "New Wing"]
        surge = new_wing[new_wing["part"] == "surge"]["log_offset"].abs()
        recovery = new_wing[new_wing["part"] == "recovery"]["log_offset"].abs()
        summary["new_wing_peak_abs_surge"] = float(surge.max()) if len(surge) else None
        summary["new_wing_mean_abs_last20_recovery"] = mean_of_last(recovery.tolist())
        shift = new_wing["median_log_shift"].abs()
        summary["new_wing_peak_abs_median_shift_surge"] = (float(shift[new_wing["part"] == "surge"].max())
                                                           if len(surge) else None)
    return summary


def compute_metrics(frame: pd.DataFrame, spec: Spec, probe_series: Mapping[str, Sequence[float]]) -> dict:
    scored = frame if spec.scored_part is None else frame[frame["part"] == spec.scored_part]
    hits = ((scored["actual"] >= scored["low"]) & (scored["actual"] <= scored["high"])).to_numpy()
    wings = {w: {"n": int(len(g)), "coverage": coverage(g["low"], g["high"], g["actual"])}
             for w, g in scored.groupby("wing")}
    units = {f"{w}|{d}": {"n": int(len(g)), "coverage": coverage(g["low"], g["high"], g["actual"])}
             for (w, d), g in scored.groupby(["wing", "department"])}
    metrics: dict = {
        "n": int(len(scored)), "coverage": coverage(scored["low"], scored["high"], scored["actual"]),
        "mae": mean_abs_error(scored["estimate"], scored["actual"]),
        "coverage_by_wing": wings, "coverage_by_unit": units,
        "worst_wing_coverage": min(w["coverage"] for w in wings.values()),
        "outcomes_until_rolling30_075": outcomes_until_rolling(hits),
        "outcomes_until_rolling30_075_sustained": outcomes_until_rolling_sustained(hits),
        "share_out_of_support": float(scored["out_of_support"].mean()),
        "offset": _offset_summary(frame, spec),
    }
    if spec.name == "S3":
        surge = frame[frame["part"] == "surge"]
        metrics["surge_part"] = {"n": int(len(surge)), "coverage": coverage(surge["low"], surge["high"], surge["actual"]),
                                 "mae": mean_abs_error(surge["estimate"], surge["actual"])}
    if spec.focus is not None:
        label, column, value = spec.focus
        mask = (scored[column] == value).to_numpy()
        cov20, n20 = first_n_coverage(hits, mask)
        focus_hits = hits[mask]
        metrics["focus"] = {"unit": label, "first20_coverage": cov20, "first20_n": n20,
                            "n_in_replay": int(mask.sum()),
                            "outcomes_until_rolling30_075": outcomes_until_rolling(focus_hits),
                            "outcomes_until_rolling30_075_sustained": outcomes_until_rolling_sustained(focus_hits)}
    if spec.name == "S5":
        metrics["site_new"] = _site_new_metrics(scored, hits)
    if spec.probes:
        metrics["probe"] = _probe_metrics(probe_series)
    return metrics


def _site_new_metrics(scored: pd.DataFrame, hits: np.ndarray) -> dict:
    """S5, criterion 5: coverage of the first 20 site-new rows, and of the established-site rows in the same row span."""
    is_new = (scored["site"] == NEW_SITE).to_numpy()
    positions = np.flatnonzero(is_new)[:FIRST_N]
    if len(positions) == 0:
        return {"first20_coverage": None, "first20_n": 0, "comparator_established_new_wing": None, "comparator_n": 0,
                "comparator_all_established": None, "comparator_all_established_n": 0, "span": None}
    span = np.zeros(len(scored), dtype=bool)
    span[positions[0]:positions[-1] + 1] = True
    established = span & ~is_new
    established_new_wing = established & (scored["wing"] == "New Wing").to_numpy()
    return {"first20_coverage": float(hits[positions].mean()), "first20_n": int(len(positions)),
            "comparator_established_new_wing": float(hits[established_new_wing].mean()) if established_new_wing.any() else None,
            "comparator_n": int(established_new_wing.sum()),
            "comparator_all_established": float(hits[established].mean()) if established.any() else None,
            "comparator_all_established_n": int(established.sum()),
            "span": [int(positions[0]), int(positions[-1])]}


def _probe_metrics(series: Mapping[str, Sequence[float]]) -> dict:
    primary = list(series["primary"])
    first_five = primary[:FORCED_ZERO_FEEDBACKS + 1]
    return {"largest_relative_move": largest_relative_move(primary),
            "largest_relative_move_first5_feedbacks": largest_relative_move(first_five),
            "n_feedbacks": max(len(primary) - 1, 0), "estimates_primary": primary,
            "largest_relative_move_by_wing_probe": {k: largest_relative_move(v) for k, v in series.items() if k != "primary"}}


# ------------------------------------------------------------------------------------------------ run
def hierarchy_hash(root: Path) -> str:
    return hashlib.sha256((root / HIERARCHY_R_FILE).read_bytes()).hexdigest()


def run_scenario(spec: Spec, arm: str, setting: Mapping, model_dir: Path, work: Path, r_file: Path) -> dict:
    started = time.time()
    store = Store(f"sqlite:///{(work / f'{spec.name}-{arm}.db').as_posix()}")
    try:
        pipe = make_pipeline(model_dir, store, setting, r_file)
        frame, probes = replay(pipe, spec, f"{spec.name}-{arm}")
    finally:
        store.engine.dispose()
    metrics = compute_metrics(frame, spec, probes)
    metrics["runtime_seconds"] = round(time.time() - started, 1)
    return metrics


def run(out_dir: Path, smoke: bool = False, report_only_everywhere: bool = False, log=print) -> dict:
    root = project_root()
    started = time.time()
    frozen = json.loads((root / HIERARCHY_R_FILE).read_text(encoding="utf-8"))
    r_file = root / HIERARCHY_R_FILE
    base_cfg = configure_from_champion(load_config(root), root)
    real_frame = pd.read_csv(root / base_cfg["paths"]["work_dir"] / "labelled.csv")
    frames, synth_info = synth_frames(smoke)
    caps = {s: (SMOKE_ROWS if smoke else REAL_CAPS[s]) for s in SCENARIOS}
    specs = build_specs(real_frame, frames, base_cfg, caps, smoke)
    settings = arm_settings(frozen)
    arms_for = {s: (["A", "B"] if smoke else (list(settings) if (report_only_everywhere or s in REPORT_ONLY_SCENARIOS)
                                              else ["A", "B"])) for s in SCENARIOS}
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="opd-stress-", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        log("building models (this is the slow part of the start-up) ...")
        real_cfg = copy.deepcopy(base_cfg)
        build_models(real_frame, real_cfg, work / "real", calibration_month=S1_TRAIN_THROUGH + 1)
        synth_cfg = copy.deepcopy(base_cfg)
        base = frames["base"]
        train = base[pd.to_datetime(base["date"]).dt.month <= SYNTH_CALIBRATION_MONTH]
        build_models(train, synth_cfg, work / "synth", calibration_month=SYNTH_CALIBRATION_MONTH)
        model_dirs = {"real": work / "real" / "champion", "synth": work / "synth" / "champion"}
        for name in SCENARIOS:
            spec = specs[name]
            results[name] = {"description": spec.description, "n_rows": int(len(spec.rows)), "arms": {}}
            if spec.notes:
                results[name]["notes"] = spec.notes
            for arm in arms_for[name]:
                results[name]["arms"][arm] = run_scenario(spec, arm, settings[arm], model_dirs[spec.model], work, r_file)
                log(f"{name} arm {arm}: coverage {results[name]['arms'][arm]['coverage']:.3f} "
                    f"mae {results[name]['arms'][arm]['mae']:.2f} ({results[name]['arms'][arm]['runtime_seconds']} s)")
    by_scenario = {s: results[s]["arms"] for s in SCENARIOS}
    payload = {
        "meta": {
            "mode": "smoke" if smoke else "real", "scenario_note": SCENARIO_NOTE,
            "seeds": {**synth_info, "model_random_state": base_cfg["model"]["random_state"],
                      "s5_new_site_rule": f"rows {NEW_SITE_START + 1}, {NEW_SITE_START + 3}, ... (every second row after "
                                          f"the first {NEW_SITE_START}) are '{NEW_SITE}'; no random numbers",
                      "row_thinning": "none" if not smoke and all(v is None for v in caps.values()) else caps},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "opd": opd.__version__, "hierarchy_r_sha256": hierarchy_hash(root)},
            "constants": {"r": frozen["r"], "sigma": frozen["sigma"], "kappa_s": frozen["kappa_s"], "c": frozen["c"],
                          "arms": {k: v for k, v in settings.items()}, "feedback_delay_rows": FEEDBACK_DELAY_ROWS},
            "runtime_seconds": round(time.time() - started, 1),
            "arms_per_scenario": arms_for,
        },
        "scenarios": results,
        "criteria": evaluate_criteria(by_scenario),
    }
    write_outputs(payload, out_dir)
    return payload


SCENARIO_NOTE = ("SYNTHETIC OR REPLAYED SCENARIOS, NOT A REAL CLINIC: S2-S4 and S7 are generator regimes, S1, S5 and S6 "
                 "replay the project's labelled data. They test the method.")


# ------------------------------------------------------------------------------------------------ output
def _clean(value):
    """JSON-safe copy: numpy to python, NaN/inf to None, tuples to lists."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else float(value)
    return value


def write_outputs(payload: Mapping, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned = _clean(payload)
    (out_dir / RESULTS_JSON).write_text(json.dumps(cleaned, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / RESULTS_MD).write_text(render_markdown(cleaned), encoding="utf-8")


def _f(value, digits: int = 3) -> str:
    return "-" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def _arm_rows(arms: Mapping[str, dict], spec_name: str) -> list[tuple[str, list[str]]]:
    names = list(arms)
    rows: list[tuple[str, list[str]]] = [
        ("outcomes scored", [str(arms[a]["n"]) for a in names]),
        ("overall coverage (80% range)", [_f(arms[a]["coverage"]) for a in names]),
    ]
    wings = sorted({w for a in names for w in arms[a]["coverage_by_wing"]})
    for w in wings:
        rows.append((f"coverage {w}", [f"{_f(arms[a]['coverage_by_wing'][w]['coverage'])} (n={arms[a]['coverage_by_wing'][w]['n']})"
                                       if w in arms[a]["coverage_by_wing"] else "-" for a in names]))
    rows += [("worst-wing coverage", [_f(arms[a]["worst_wing_coverage"]) for a in names]),
             ("MAE of the headline estimate (min)", [_f(arms[a]["mae"], 2) for a in names])]
    focus = arms[names[0]].get("focus")
    if focus:
        rows.append((f"first-{FIRST_N} coverage, {focus['unit']} (n={focus['first20_n']})",
                     [_f(arms[a]["focus"]["first20_coverage"]) for a in names]))
        rows.append((f"outcomes until rolling-30 coverage >= 0.75, {focus['unit']}",
                     [_f(arms[a]["focus"]["outcomes_until_rolling30_075"]) for a in names]))
    rows.append(("outcomes until rolling-30 coverage >= 0.75 (first time)", [_f(arms[a]["outcomes_until_rolling30_075"]) for a in names]))
    rows.append(("... and staying there (report only)", [_f(arms[a]["outcomes_until_rolling30_075_sustained"]) for a in names]))
    for w in wings:
        rows.append((f"mean log offset, {w}, last {LAST_N}", [_f(arms[a]["offset"]["mean_last20_by_wing"].get(w)) for a in names]))
    if spec_name == "S3":
        rows.append(("peak |log offset| New Wing during surge", [_f(arms[a]["offset"]["new_wing_peak_abs_surge"]) for a in names]))
        rows.append(("mean |log offset| New Wing, last 20 recovery",
                     [_f(arms[a]["offset"]["new_wing_mean_abs_last20_recovery"]) for a in names]))
        rows.append(("surge part: coverage / MAE", [f"{_f(arms[a]['surge_part']['coverage'])} / {_f(arms[a]['surge_part']['mae'], 2)}"
                                                    for a in names]))
    if spec_name == "S5":
        rows.append(("site-new first-20 coverage", [_f(arms[a]["site_new"]["first20_coverage"]) for a in names]))
        rows.append(("established New-Wing rows, same span (n)",
                     [f"{_f(arms[a]['site_new']['comparator_established_new_wing'])} (n={arms[a]['site_new']['comparator_n']})"
                      for a in names]))
        rows.append(("all established rows, same span (report only)",
                     [_f(arms[a]["site_new"]["comparator_all_established"]) for a in names]))
    if spec_name == "S6":
        rows.append(("largest single-feedback move of the probe estimate", [_f(arms[a]["probe"]["largest_relative_move"], 4) for a in names]))
        rows.append(("... over the first five forced feedbacks only", [_f(arms[a]["probe"]["largest_relative_move_first5_feedbacks"], 4)
                                                                     for a in names]))
    rows.append(("share of requests outside the training range", [_f(arms[a]["share_out_of_support"]) for a in names]))
    return rows


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def _criterion_detail(key: str, c: dict) -> str:
    if key == "1":
        return "; ".join(f"{s} {_f(v['coverage_b'])} {'ok' if v['pass'] else 'OUT'}" for s, v in c["per_scenario"].items())
    if key == "2":
        return "; ".join(f"{s} A {_f(v['worst_wing_a'])} B {_f(v['worst_wing_b'])}"
                         f"{'' if v['pass'] else ' FAIL'}" + ("" if not v['gain_required'] else f" (gain {'ok' if v['gain_ok'] else 'FAIL'})")
                         for s, v in c["per_scenario"].items())
    if key == "3":
        return "; ".join(f"{s} A {_f(v['mae_a'], 2)} B {_f(v['mae_b'], 2)} ratio {_f(v['ratio'])}{'' if v['pass'] else ' FAIL'}"
                         for s, v in c["per_scenario"].items())
    if key == "4":
        return f"largest relative move of the probe estimate (B) = {_f(c['largest_relative_move_b'], 4)} (limit 0.10)"
    if key == "5":
        return (f"site-new first-{FIRST_N} {_f(c['first20_site_new_b'])} (n={c['n_first20']}) vs established New-Wing "
                f"{_f(c['comparator_established_new_wing_b'])} (n={c['n_comparator']}), allowed gap 0.10"
                + (f"; {c['note']}" if c.get("note") else ""))
    return (f"mean |offset| last 20 recovery {_f(c['mean_abs_offset_last20_recovery_b'], 4)} vs 0.5 x peak "
            f"{_f(c['peak_abs_offset_surge_b'], 4)}" + (f"; {c['note']}" if c.get("note") else ""))


def render_markdown(payload: Mapping) -> str:
    meta, scenarios, criteria = payload["meta"], payload["scenarios"], payload["criteria"]
    lines = ["# V4 stress replay: arm A (hierarchy off) against arm B (hierarchy on)", "",
             f"Mode: **{meta['mode']}**. {meta['scenario_note']} These numbers describe how the method behaves on "
             "these constructed or replayed streams; they say nothing about how any real clinic will behave.", "",
             "A = V4 as it is today (hierarchy.enabled false). B = hierarchy on, with r and sigma read unchanged from "
             f"`{HIERARCHY_R_FILE}` (sha256 `{meta['versions']['hierarchy_r_sha256'][:16]}...`), kappa_s "
             f"{meta['constants']['kappa_s']}, c {meta['constants']['c']}. B_low and B_high (c and kappa_s halved and "
             "doubled) are report only and are never used to judge a criterion. Both arms replay the same rows; "
             f"feedback arrives {meta['constants']['feedback_delay_rows']} rows after its prediction.", "",
             "## Criteria, as declared before the run", ""]
    lines += [f"{i}. {CRITERIA_TEXT[i]}" for i in range(1, 7)]
    lines += ["", "Boundaries count as met. Coverage is the share of outcomes inside the shown range; the worst wing is the "
              "lowest coverage among the wings present, with no minimum count. See the module docstring of "
              "`src/opd/cli/stress_replay.py` for the full measurement rules.", "", "## Criteria result for B", ""]
    rows = [[k, CRITERIA_TEXT[int(k)], f"**{criteria[k]['result']}**", _criterion_detail(k, criteria[k])] for k in "123456"]
    lines += _table(["#", "Criterion", "Result", "Numbers"], rows)
    failed = [k for k in "123456" if not criteria[k]["pass"]]
    lines += ["", ("**B does not meet all six criteria.** Failed: " + ", ".join(f"({k})" for k in failed) + ". "
                   "The failures are reported as they are; nothing was retuned and the run is not repeated.")
              if failed else "B meets all six criteria in this run.", ""]
    lines += ["## Per scenario: A against B", ""]
    for name in SCENARIOS:
        block = scenarios[name]
        arms = block["arms"]
        judged = {a: arms[a] for a in ("A", "B") if a in arms}
        lines += [f"### {name}: {block['description']}", "", f"Rows replayed: {block['n_rows']}.", ""]
        body = _arm_rows(judged, name)
        lines += _table(["metric", *judged], [[label, *cells] for label, cells in body])
        extra = {a: arms[a] for a in arms if a not in ("A", "B")}
        if extra:
            lines += ["", "Report only (halved and doubled c and kappa_s; not used for any verdict):", ""]
            sel = {a: arms[a] for a in ("B", *extra)}
            sel_rows = _arm_rows(sel, name)
            keep = {"overall coverage (80% range)", "worst-wing coverage", "MAE of the headline estimate (min)"}
            lines += _table(["metric", *sel], [[label, *cells] for label, cells in sel_rows if label in keep])
        lines.append("")
    lines += ["## Judgement calls and limits", "",
              "- Scoring uses the SHOWN range and headline estimate (rounded to 0.1, as a patient sees them); the S6 probe "
              "uses the unrounded logged estimate.",
              "- S5 criterion 5 compares against the established site's New-Wing rows over the same span; that set can be "
              "small (its size is printed). The coverage of all established rows in the span is shown beside it.",
              "- S6 scores coverage and MAE against the TRUE waits; only the feedback of the first five rows was forced to 0.",
              "- S3 criteria 1 to 3 use the recovery part only. The New Wing shift stays +14 minutes in recovery, so the "
              "offset has not returned to zero by design of the generator; criterion 6 compares it with the surge peak as "
              "declared.",
              "- The explanation (drivers) step is skipped in the harness for speed; it does not enter the range or the "
              "estimate.",
              "- Coverage values on small counts move in steps of 1/n; read the n next to each number.", "",
              f"Seeds and versions: see `{RESULTS_JSON}` (meta). Runtime {meta['runtime_seconds']} s.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help=f"output folder (default {DEFAULT_OUT}; a temp folder with --smoke)")
    parser.add_argument("--smoke", action="store_true", help="tiny sizes, temp folder; only checks that the harness runs")
    args = parser.parse_args(argv)
    root = project_root()
    real_out = (root / DEFAULT_OUT).resolve()
    if args.smoke:
        out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="opd-stress-smoke-"))
        if out.resolve() == real_out:
            print("--smoke must not write to the real output folder", file=sys.stderr)
            return 2
    else:
        out = Path(args.out) if args.out else root / DEFAULT_OUT
        if not out.is_absolute():
            out = root / out
        if (out / RESULTS_JSON).exists():
            print(f"{out / RESULTS_JSON} already exists: the real run is executed once; remove it deliberately to rerun",
                  file=sys.stderr)
            return 5
    payload = run(out, smoke=args.smoke)
    print(json.dumps({"out": str(out), "mode": payload["meta"]["mode"], "runtime_seconds": payload["meta"]["runtime_seconds"],
                      "criteria": {k: payload["criteria"][k]["result"] for k in "123456"}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
