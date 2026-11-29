"""Simulate my hospital: the user describes a hospital, the lab generates its past and future days and scores the forecast.

The model predicts a patient's wait AT ARRIVAL from the queue NOW; it does not look days ahead. So a forecast for a future
day has to assume a queue. This module assumes the TYPICAL queue of the history (mean patients ahead per wing and
department, the global mean for a unit never seen) and keeps the day's known staffing and consult inputs. The forecast is
therefore flat beyond what the typical state says. With ``rolling`` the typical queue and the model's own corrections adapt
from the outcomes of EARLIER days only: day d never sees the queue or the wait of day d or of any later day.

The TRUTH is the generated wait of each row (made with its true queue). It is returned only when ``reveal`` is on.
Everything here is SYNTHETIC; nothing is written to production state (the scoring runs in an isolated ``LabSession``).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from opd.data.schema import TARGET
from opd.data.synthetic import _month_frame, load_synth_config
from opd.lab.config import load_lab_config
from opd.lab.generate import _centred
from opd.lab.panel import build_panel, frame_hash, run_id
from opd.lab.session import LabSession
from opd.serving.pipeline import ServingPipeline

NUMBER_FIELDS = ("doctors", "wings", "patients_per_day", "avg_consult", "history_days", "horizon_days", "seed")
BODY_FIELDS = (*NUMBER_FIELDS, "preset", "days", "rolling", "reveal")
DOCTORS_MIN, DOCTORS_MAX = 1, 10
HISTORY_STREAM, HORIZON_STREAM = 0, 1
FLATNESS_NOTE = (
    "The model needs the current queue and staffing to predict a wait. For a future day the queue is not known yet, so the "
    "forecast uses the typical queue of the history together with the day's known staffing. It therefore goes flat: it "
    "cannot see a surge or a new wing coming. With 'Rolling' on, each day's real outcomes are fed back as the days pass, "
    "so the typical queue and the model's corrections adapt for the days that follow."
)


# ------------------------------------------------------------------------------------------------ validation
def _number(name: str, spec: dict, value: object) -> int | float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{spec['label']} ({name}) must be a number, got {value!r}")
    if spec["type"] == "int":
        if value != int(value):
            raise ValueError(f"{spec['label']} ({name}) must be a whole number, got {value!r}")
        value = int(value)
    else:
        value = float(value)
    if not spec["min"] <= value <= spec["max"]:
        raise ValueError(f"{spec['label']} ({name}) must be between {spec['min']} and {spec['max']}, got {value}")
    return value


def validate_params(body: dict, lab_cfg: dict | None = None) -> dict:
    """The request with defaults filled in and ``days`` as a sorted list of unique day numbers. Raises ``ValueError``
    (readable message) for an unknown name, a wrong type, a value outside its bounds, a bad day list or a run that
    would score more than ``limits.sim_rows_max`` visits."""
    lab_cfg = lab_cfg or load_lab_config()
    sim = lab_cfg["simulate"]
    unknown = sorted(set(body) - set(BODY_FIELDS))
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(unknown)}")
    clean: dict = {name: _number(name, sim["controls"][name], body.get(name, sim["controls"][name]["default"]))
                   for name in NUMBER_FIELDS}
    clean["preset"] = body.get("preset", sim["default_preset"])
    if clean["preset"] not in sim["presets"]:
        raise ValueError(f"preset must be one of: {', '.join(sim['presets'])}")
    for flag in ("rolling", "reveal"):
        clean[flag] = body.get(flag, False)
        if not isinstance(clean[flag], bool):
            raise ValueError(f"{flag} must be true or false")
    horizon = clean["horizon_days"]
    days = body.get("days")
    if days is None:
        days = list(range(1, horizon + 1))
    if (not isinstance(days, list | tuple) or not days
            or any(isinstance(d, bool) or not isinstance(d, int) or not 1 <= d <= horizon for d in days)):
        raise ValueError(f"days must be a non-empty list of day numbers between 1 and {horizon}")
    clean["days"] = sorted(set(days))
    cap = lab_cfg["limits"]["sim_rows_max"]
    work = clean["patients_per_day"] * horizon
    if work > cap:
        raise ValueError(f"Too many visits to score: {clean['patients_per_day']} patients a day x {horizon} forecast days = "
                         f"{work}, and at most {cap} can be scored in one run. Reduce the forecast days or the patients per day.")
    return clean


# --------------------------------------------------------------------------------------------------- the world
@dataclass
class World:
    """The generated hospital: ``history`` (context, never scored) and one true frame per forecast day (day 1 first)."""

    history: pd.DataFrame
    days: list[pd.DataFrame]
    horizon_wings: list[str]
    warnings: list[str] = field(default_factory=list)


def _regime(preset: str, phase: int, synth: dict, sim: dict, scale: float) -> dict:
    """The generator regime of a preset in a phase (history or forecast), months=[1], queue range scaled by arrivals."""
    regimes = {r["name"]: r for r in synth["regimes"]}
    base, surge = copy.deepcopy(regimes["baseline"]), copy.deepcopy(regimes["surge"])
    regime = surge if preset == "surge" else base
    if preset == "busy":
        regime["patients_ahead"] = list(sim["busy_queue_range"])
    if preset == "new_wing_opens" and phase == HORIZON_STREAM:       # only New Wing's level and noise change
        regime["coef"]["New Wing"] = surge["coef"]["New Wing"]
        regime["noise_sd"]["New Wing"] = surge["noise_sd"]["New Wing"]
    low, high = (min(sim["queue_max"], max(0, int(round(v * scale)))) for v in regime["patients_ahead"])
    regime["patients_ahead"] = [low, max(low, high)]
    regime["months"] = [1]
    return regime


def _phase_cfg(regime: dict, synth: dict, params: dict, lab_cfg: dict, wings: list[str]) -> dict:
    gen = lab_cfg["generation"]
    features = copy.deepcopy(synth["features"])
    features["doctors_on_duty"] = [int(v) for v in _centred(
        params["doctors"], gen["doctors_half_width"], *features["doctors_on_duty"])]
    features["avg_consult_min"] = _centred(params["avg_consult"], gen["consult_half_width"], *features["avg_consult_min"])
    total = sum(features["wing"][w] for w in wings)
    features["wing"] = {w: features["wing"][w] / total for w in wings}
    return {"regimes": [regime], "features": features, "wait_clip_min": synth["wait_clip_min"]}


def _day_frame(cfg: dict, stream: list[int], date: pd.Timestamp, n: int, tag: str, source: str) -> pd.DataFrame:
    """One day of ``n`` visits drawn from its own random stream ``stream`` (so a day never depends on how many other days
    exist), with the columns of the project's data."""
    rng = np.random.default_rng(stream)
    frame = _month_frame(rng, cfg, 1, pd.DatetimeIndex([date] * n))
    frame.insert(0, "record_id", [f"{tag}-{i:03d}" for i in range(1, n + 1)])
    frame["source"] = source
    return frame


def build_world(params: dict, lab_cfg: dict | None = None, synth_cfg: dict | None = None) -> World:
    """History + forecast days from the validated ``params``. Deterministic: the same params give identical frames; the
    frame of forecast day d does not depend on ``horizon_days`` and the history does not depend on it either."""
    lab_cfg = lab_cfg or load_lab_config()
    sim, gen = lab_cfg["simulate"], lab_cfg["generation"]
    synth = synth_cfg or load_synth_config()
    all_wings = list(synth["features"]["wing"])
    new_wing = all_wings[-1]
    notes: list[str] = []
    if params["preset"] == "new_wing_opens":
        existing = all_wings[:min(params["wings"], sim["existing_wings_max"])]
        history_wings, horizon_wings = existing, [*existing, new_wing]
        notes.append(f"New wing opens: the hospital starts with {' and '.join(existing)} and {new_wing} opens on forecast "
                     f"day 1. {new_wing} has no history, so the typical (global) queue is used for it.")
    else:
        history_wings = horizon_wings = all_wings[:params["wings"]]
    scale = params["patients_per_day"] / sim["queue_reference_arrivals"]
    history_cfg = _phase_cfg(_regime(params["preset"], HISTORY_STREAM, synth, sim, scale), synth, params, lab_cfg, history_wings)
    horizon_cfg = _phase_cfg(_regime(params["preset"], HORIZON_STREAM, synth, sim, scale), synth, params, lab_cfg, horizon_wings)

    n, seed, start = params["patients_per_day"], params["seed"], pd.Timestamp(gen["start_date"])
    history = pd.concat([_day_frame(history_cfg, [seed, HISTORY_STREAM, k], start + timedelta(days=k), n,
                                    f"{sim['id_prefix']}H{k + 1:02d}", sim["source"])
                         for k in range(params["history_days"])], ignore_index=True)
    first = start + timedelta(days=params["history_days"])
    days = []
    for d in range(1, params["horizon_days"] + 1):
        day = _day_frame(horizon_cfg, [seed, HORIZON_STREAM, d], first + timedelta(days=d - 1), n,
                         f"{sim['id_prefix']}F{d:02d}", sim["source"])
        day.insert(2, "day", d)
        days.append(day)
    queue = float(history["patients_ahead"].mean())
    if queue > lab_cfg["warnings"]["queue_above_training"]:
        notes.append(f"The typical queue is {queue:.0f} patients, above the {lab_cfg['warnings']['queue_above_training']} the "
                     f"model was trained on; expect larger errors.")
    if queue < lab_cfg["warnings"]["avg_queue_below"]:
        notes.append(f"The typical queue is only {queue:.0f} patients; almost nobody waits, so the model is judged on "
                     f"near-empty clinics.")
    if params["wings"] == 1 and params["preset"] != "new_wing_opens":
        notes.append("One wing only: per-wing differences do not exist in this hospital.")
    return World(history=history, days=days, horizon_wings=horizon_wings, warnings=notes)


# ------------------------------------------------------------------------------------------------ typical state
class TypicalQueue:
    """The queue a forecast assumes: the mean ``patients_ahead`` per (wing, department) of the rows seen so far, and the
    global mean for a unit never seen. ``update`` moves it toward one more day's OBSERVED queues (EWMA)."""

    def __init__(self, frame: pd.DataFrame):
        self.by_unit: dict[tuple[str, str], float] = {
            key: float(value) for key, value in frame.groupby(["wing", "department"])["patients_ahead"].mean().items()}
        self.overall = float(frame["patients_ahead"].mean())

    def lookup(self, wing: str, department: str) -> float:
        return self.by_unit.get((wing, department), self.overall)

    def update(self, observed: pd.DataFrame, lam: float) -> None:
        """New value of a unit = (1 - lam) * its current value (the global mean for a new unit) + lam * today's mean queue."""
        for key, value in observed.groupby(["wing", "department"])["patients_ahead"].mean().items():
            self.by_unit[key] = (1 - lam) * self.lookup(*key) + lam * float(value)
        self.overall = (1 - lam) * self.overall + lam * float(observed["patients_ahead"].mean())

    def requests(self, day: pd.DataFrame) -> pd.DataFrame:
        """The day's rows as forecast requests: the true queue is replaced by the typical one (whole patients)."""
        out = day.copy()
        typical = [self.lookup(w, d) for w, d in zip(out["wing"], out["department"], strict=True)]
        out["patients_ahead"] = np.maximum(0, np.rint(typical)).astype(int)
        return out


def typical_state(history: pd.DataFrame, typical: TypicalQueue, horizon_wings: list[str]) -> dict:
    """What the forecast starts from, by wing (from the history rows only)."""
    wings = []
    for wing, rows in history.groupby("wing"):
        by_department = rows.groupby("department")["patients_ahead"].mean()
        wings.append({"wing": wing, "queue": round(float(rows["patients_ahead"].mean()), 1),
                      "doctors": round(float(rows["doctors_on_duty"].mean()), 1),
                      "consult_min": round(float(rows["avg_consult_min"].mean()), 1),
                      "by_department": {d: round(float(v), 1) for d, v in by_department.items()}})
    seen = {w["wing"] for w in wings}
    return {"global_queue": round(typical.overall, 1), "by_wing": wings,
            "wings_without_history": [w for w in horizon_wings if w not in seen],
            "note": "Queue = mean patients ahead in the history. A wing with no history uses the global queue. The forecast "
                    "keeps each day's own staffing and consult time."}


# --------------------------------------------------------------------------------------------------- forecast
def plan_action_sample(selected: list[int], sizes: list[int], cap: int) -> dict[int, np.ndarray]:
    """Which rows of each selected day are re-scored for the action card: all of them when they fit in ``cap``, else an
    evenly spaced, deterministic pick over the rows of the selected days (in day order)."""
    total = sum(sizes[d - 1] for d in selected)
    picks = np.arange(total) if total <= cap else np.unique(np.linspace(0, total - 1, cap).round().astype(int))
    plan: dict[int, np.ndarray] = {}
    offset = 0
    for d in selected:
        size = sizes[d - 1]
        plan[d] = picks[(picks >= offset) & (picks < offset + size)] - offset
        offset += size
    return plan


@dataclass
class Forecast:
    scored: list[pd.DataFrame]                                  # per forecast day: the requests + p10, p50, p90, estimate
    start: dict                                                 # typical state at the start
    final_queue: float                                          # the global typical queue after the last day
    pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]]       # "add" / "cut": (estimate before, estimate after) per day


def run_forecast(session: LabSession, history: pd.DataFrame, days: list[pd.DataFrame], *, rolling: bool, lam: float,
                 horizon_wings: list[str], plan: dict[int, np.ndarray] | None = None) -> Forecast:
    """Forecast every day IN ORDER. Day d's requests are built from the history and (rolling) days < d only; the day's true
    queue and wait are used only AFTER its predictions exist (to adapt, when rolling). ``plan`` lists, per day, the rows
    re-scored with one doctor more or fewer, in the same state as the day's own forecast."""
    typical = TypicalQueue(history)
    start = typical_state(history, typical, horizon_wings)
    scored_days: list[pd.DataFrame] = []
    pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"add": [], "cut": []}
    for d, day in enumerate(days, start=1):
        requests = typical.requests(day)
        scored = session.score(requests, rolling=False)
        scored_days.append(scored)
        rows = (plan or {}).get(d)
        if rows is not None and len(rows):
            base = requests.iloc[rows]
            before = scored["estimate"].to_numpy()[rows]
            for name, step in (("add", 1), ("cut", -1)):
                doctors = (base["doctors_on_duty"] + step).clip(DOCTORS_MIN, DOCTORS_MAX)
                keep = (doctors != base["doctors_on_duty"]).to_numpy()
                if keep.any():
                    moved = base[keep].copy()
                    moved["doctors_on_duty"] = doctors[keep].to_numpy()
                    pairs[name].append((before[keep], session.score(moved, rolling=False)["estimate"].to_numpy()))
        if rolling:
            session.report_outcomes(scored)
            typical.update(day, lam)
    return Forecast(scored=scored_days, start=start, final_queue=typical.overall, pairs=pairs)


# ----------------------------------------------------------------------------------------------------- output
def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


def day_summary(day: int, scored: pd.DataFrame, over: float, reveal: bool) -> dict:
    """One forecast day. ``mean_actual`` exists ONLY when ``reveal`` is true (the key is absent otherwise)."""
    estimate = scored["estimate"].to_numpy(dtype=float)
    row = {"day": day, "date": str(scored["date"].iloc[0]), "n": int(len(scored)),
           "mean_estimate": _round(estimate.mean()), "mean_p10": _round(scored["p10"].mean()),
           "mean_p90": _round(scored["p90"].mean()), "share_over": _round(np.mean(estimate > over), 4),
           "mean_queue_assumed": _round(scored["patients_ahead"].mean(), 1)}
    if reveal:
        row["mean_actual"] = _round(scored[TARGET].mean())
    return row


def _direction(name: str, pairs: list[tuple[np.ndarray, np.ndarray]], over: float, sim: dict) -> dict | None:
    if not pairs:
        return None
    before = np.concatenate([p[0] for p in pairs])
    after = np.concatenate([p[1] for p in pairs])
    b, a = _round(before.mean(), 1), _round(after.mean(), 1)
    share_before, share_after = float(np.mean(before > over)), float(np.mean(after > over))
    shares = f"share over {over:g} min: {share_before:.0%} -> {share_after:.0%}"
    out = {"rows": int(len(before)), "mean_before": b, "mean_after": a,
           "share_over_before": _round(share_before, 4), "share_over_after": _round(share_after, 4)}
    if name == "add":
        saved = float(before.mean() - after.mean())
        threshold = sim["recommend_add_min_saved"]
        verb = "lowers" if saved >= 0 else "raises"
        verdict = (f"Recommended (it saves at least {threshold:g} min)." if saved >= threshold
                   else f"Below the {threshold:g}-minute threshold, so not clearly worth it.")
        out.update(minutes_saved=_round(saved, 1), recommended=bool(saved >= threshold),
                   sentence=f"Adding a doctor on these days {verb} the expected wait by {abs(saved):.1f} min ({shares}). {verdict}")
    else:
        added = float(after.mean() - before.mean())
        threshold = sim["cut_warn_min_added"]
        verb = "raises" if added >= 0 else "lowers"
        verdict = (f"not recommended: it adds {threshold:g} min or more of waiting." if added >= threshold
                   else f"the change is small (under {threshold:g} min), so it is acceptable only if the extra wait is tolerable.")
        out.update(minutes_added=_round(added, 1), recommended=False,
                   sentence=f"Cutting a doctor on these days {verb} the expected wait by {abs(added):.1f} min ({shares}); {verdict}")
    return out


def action_card(forecast: Forecast, sample_rows: int, over: float, sim: dict) -> dict:
    add, cut = _direction("add", forecast.pairs["add"], over, sim), _direction("cut", forecast.pairs["cut"], over, sim)
    notes = []
    if add is None:
        notes.append(f"No sampled patient could get another doctor: every one already has the maximum of {DOCTORS_MAX}.")
    if cut is None:
        notes.append(f"No sampled patient could lose a doctor: every one already has the minimum of {DOCTORS_MIN}.")
    return {"over_minutes": over, "sample_rows": sample_rows, "add": add, "cut": cut, "notes": notes,
            "method": "A deterministic sample of the forecast visits on the selected days is predicted again with one doctor "
                      "more or fewer (kept between 1 and 10), by the same model in the same state. No revenue is estimated."}


def simulate(pipeline: ServingPipeline, body: dict, lab_cfg: dict | None = None) -> dict:
    """The response of ``POST /lab/simulate`` (see the module docstring). Raises ``ValueError`` for bad settings."""
    lab_cfg = lab_cfg or load_lab_config()
    sim = lab_cfg["simulate"]
    params = validate_params(body, lab_cfg)
    selected, reveal, over = params["days"], params["reveal"], float(sim["over_minutes"])
    world = build_world(params, lab_cfg)
    plan = plan_action_sample(selected, [len(day) for day in world.days], lab_cfg["limits"]["action_sample"])
    with LabSession(pipeline) as session:
        forecast = run_forecast(session, world.history, world.days, rolling=params["rolling"], lam=sim["ewma_lambda"],
                                horizon_wings=world.horizon_wings, plan=plan)
        timing = session.latency()

    days = [day_summary(d, scored, over, reveal) for d, scored in enumerate(forecast.scored, start=1)]
    chart = [row for row in days if row["day"] in selected]
    picked = pd.concat([forecast.scored[d - 1] for d in selected], ignore_index=True)
    sample_rows = int(sum(len(rows) for rows in plan.values()))
    label = lab_cfg["labels"]["random"]
    run_params = {"tab": "simulate", **{k: params[k] for k in (*NUMBER_FIELDS, "preset", "days", "rolling")}}
    data_hash = frame_hash(pd.concat([world.history, *world.days], ignore_index=True))
    version = pipeline.loaded.manifest.version
    run = {"run_id": run_id(run_params, params["seed"], version, data_hash), "params": run_params, "seed": params["seed"],
           "model_version": version, "data_hash": data_hash}

    panel = None
    if reveal:
        scored = picked.rename(columns={TARGET: "actual"})
        panel = build_panel(scored, source=sim["source"], label=label, reference=None, cfg=lab_cfg)
        panel["latency"] = {**timing, "note": "Timing of the deployed model's predict path over every forecast and what-if row."}
        panel["run"] = run
    state = {**forecast.start, "rolling_adapted": params["rolling"]}
    if params["rolling"]:
        state["final_global_queue"] = round(forecast.final_queue, 1)
    return {
        "label": label, "warnings": world.warnings, "run": run, "panel": panel, "reveal": reveal,
        "preset": params["preset"], "rolling": params["rolling"],
        "days": days, "selected_days": selected, "series": chart,
        "summary": {"selected_days": len(selected), "over_minutes": over,
                    "mean_estimate": _round(picked["estimate"].mean()),
                    "share_over": _round(float(np.mean(picked["estimate"].to_numpy(dtype=float) > over)), 4),
                    "typical_queue": forecast.start["global_queue"]},
        "typical_state": state, "flatness_note": FLATNESS_NOTE,
        "action": action_card(forecast, sample_rows, over, sim),
    }
