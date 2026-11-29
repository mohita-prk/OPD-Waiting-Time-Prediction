"""Random-data generator of the lab: 8 controls in, a synthetic frame with the project's schema out.

It reuses ``opd.data.synthetic._month_frame`` (the same wait structure as the project's generator) with a regime built
from the controls. Everything produced here is SYNTHETIC: it shows how the model behaves under the chosen settings,
not how any real clinic behaves.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd

from opd.data.schema import DEPARTMENTS, TARGET
from opd.data.synthetic import FEATURE_ORDER, _month_frame, load_synth_config
from opd.lab.config import CONTROL_NAMES, load_lab_config


def validate_controls(controls: dict, lab_cfg: dict | None = None) -> dict:
    """The controls with defaults filled in. Raises ``ValueError`` (readable message) for an unknown name, a value of the
    wrong type or a value outside the bounds of ``config/lab.yaml``."""
    schema = (lab_cfg or load_lab_config())["controls"]
    unknown = sorted(set(controls) - set(CONTROL_NAMES))
    if unknown:
        raise ValueError(f"unknown control(s): {', '.join(unknown)}")
    clean: dict = {}
    for name, spec in schema.items():
        value = controls.get(name, spec["default"])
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
        clean[name] = value
    return clean


def _centred(centre: float, half_width: float, low: float, high: float) -> list[float]:
    """``[centre - h, centre + h]`` with h shrunk so the interval stays inside [low, high] and keeps ``centre`` as its mean."""
    half = max(0.0, min(half_width, centre - low, high - centre))
    return [centre - half, centre + half]


def build_synth_cfg(controls: dict, lab_cfg: dict, synth_cfg: dict | None = None) -> dict:
    """A ``config/synth.yaml``-shaped dict for ``_month_frame``: month 1 = the baseline regime adjusted by the controls,
    month 2 = the (unchanged) surge regime."""
    synth = copy.deepcopy(synth_cfg or load_synth_config())
    gen = lab_cfg["generation"]
    regimes = {r["name"]: r for r in synth["regimes"]}
    base, surge = copy.deepcopy(regimes["baseline"]), copy.deepcopy(regimes["surge"])
    queue_low, queue_high = _centred(controls["avg_queue"], gen["queue_half_width"], 0, 300)
    base.update(months=[1], patients_ahead=[int(round(queue_low)), int(round(queue_high))])
    base["noise_sd"] = {wing: controls["noise_sd"] for wing in base["noise_sd"]}
    surge["months"] = [2]
    features = synth["features"]
    features["doctors_on_duty"] = [int(v) for v in _centred(
        controls["doctors_mean"], gen["doctors_half_width"], *features["doctors_on_duty"])]
    features["avg_consult_min"] = _centred(controls["avg_consult"], gen["consult_half_width"], *features["avg_consult_min"])
    chosen = list(features["wing"])[:controls["wings"]]
    total = sum(features["wing"][w] for w in chosen)
    features["wing"] = {w: features["wing"][w] / total for w in chosen}
    return {"regimes": [base, surge], "features": features, "wait_clip_min": synth["wait_clip_min"]}


def collect_warnings(frame: pd.DataFrame, controls: dict, lab_cfg: dict, wait_clip: list[float]) -> list[str]:
    """Plain-language notes for settings that make the result meaningless or fragile. Thresholds are in ``config/lab.yaml``."""
    limit = lab_cfg["warnings"]
    notes: list[str] = []
    wait = frame[TARGET].to_numpy()
    low_share, high_share = float(np.mean(wait <= wait_clip[0])), float(np.mean(wait >= wait_clip[1]))
    if low_share > limit["clip_share_max"]:
        notes.append(f"{low_share:.0%} of the waits sit at the {wait_clip[0]:g}-minute floor, so most waits are the "
                     f"minimum and the accuracy numbers say little. Try a longer queue, fewer doctors or more noise.")
    if high_share > limit["clip_share_max"]:
        notes.append(f"{high_share:.0%} of the waits sit at the {wait_clip[1]:g}-minute ceiling, so the waits are cut off "
                     f"and the accuracy numbers say little. Try a shorter queue or more doctors.")
    if controls["avg_queue"] < limit["avg_queue_below"]:
        notes.append(f"The average queue is under {limit['avg_queue_below']} patients; almost nobody waits, so the model "
                     f"is judged on near-empty clinics.")
    if controls["avg_queue"] > limit["queue_above_training"]:
        notes.append(f"The average queue is above {limit['queue_above_training']} patients, longer than the queues the "
                     f"model was trained on; expect larger errors.")
    if len(frame) < limit["rows_below"]:
        notes.append(f"Only {len(frame)} rows (fewer than {limit['rows_below']}); percentages and per-group numbers are unstable.")
    if controls["wings"] == 1:
        notes.append("One wing only: per-wing comparisons and the 'new wing' history split are a single group.")
    shares = frame["department"].value_counts(normalize=True)
    for department in DEPARTMENTS:
        share = float(shares.get(department, 0.0))
        if share < limit["dept_share_below"]:
            notes.append(f"Department {department} has only {share:.0%} of the rows (under {limit['dept_share_below']:.0%}); "
                         f"its results are unreliable.")
    return notes


def generate(controls: dict, seed: int | None = None, lab_cfg: dict | None = None) -> tuple[pd.DataFrame, list[str]]:
    """``(frame, warnings)``. The frame has the columns and types of ``synthetic.generate_clean`` (wait in ``wait_min``,
    ``source`` = ``synthetic_lab``). The same controls and seed give an identical frame. ``seed`` overrides the control."""
    lab_cfg = lab_cfg or load_lab_config()
    controls = validate_controls(controls, lab_cfg)
    if seed is not None:
        seed = validate_controls({"seed": seed}, lab_cfg)["seed"]
    else:
        seed = controls["seed"]
    controls["seed"] = seed
    gen = lab_cfg["generation"]
    cfg = build_synth_cfg(controls, lab_cfg)
    rng = np.random.default_rng(seed)

    rows = controls["rows"]
    days = int(min(lab_cfg["limits"]["days_max"], max(1, math.ceil(rows / gen["rows_per_day"]))))
    day_of_row = (np.arange(rows) * days) // rows
    dates = pd.DatetimeIndex(pd.Timestamp(gen["start_date"]) + pd.to_timedelta(day_of_row, unit="D"))

    surge = np.zeros(rows, dtype=bool)
    n_surge = int(round(controls["surge_share"] * rows))
    if n_surge:
        surge[rng.choice(rows, n_surge, replace=False)] = True
    parts = [_month_frame(rng, cfg, month, dates[mask]) for month, mask in ((1, ~surge), (2, surge)) if mask.any()]
    frame = pd.concat(parts, ignore_index=True)
    frame = frame.sort_values("date", kind="stable", ignore_index=True)
    frame.insert(0, "record_id", [f"{gen['id_prefix']}{i:06d}" for i in range(1, len(frame) + 1)])
    frame["source"] = gen["source"]
    frame = frame[FEATURE_ORDER]
    return frame, collect_warnings(frame, controls, lab_cfg, cfg["wait_clip_min"])


def advanced_fixed_values(synth_cfg: dict | None = None) -> list[dict]:
    """Read-only list of the values the controls do not change (from ``config/synth.yaml``), for the Advanced section."""
    synth = synth_cfg or load_synth_config()
    baseline = next(r for r in synth["regimes"] if r["name"] == "baseline")
    features = synth["features"]
    return [
        {"key": "department_mix", "label": "Department mix (share of visits)", "value": dict(features["department"])},
        {"key": "baseline_coefficients", "label": "Baseline regime: minutes added per unit", "value": dict(baseline["coef"])},
        {"key": "wait_clip_min", "label": "Wait floor and ceiling (minutes)", "value": list(synth["wait_clip_min"])},
        {"key": "arrival_hour", "label": "Arrival hours", "value": list(features["arrival_hour"])},
        {"key": "lab_tests_pending", "label": "Lab tests pending (range)", "value": list(features["lab_tests_pending"])},
        {"key": "distance_km", "label": "Distance in km (range)", "value": list(features["distance_km"])},
        {"key": "surge_queue_range", "label": "Surge regime: patients ahead (range)",
         "value": list(next(r for r in synth["regimes"] if r["name"] == "surge")["patients_ahead"])},
    ]
