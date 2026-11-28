"""Physics baseline: how long the queue ahead takes to clear.

Two versions, compared in the backtest:

* ``simple``: patients_ahead x average consultation time / doctors_on_duty.
* ``erlang``: the M/M/c position-in-queue wait. A patient who finds ``n`` people in front of
  them and ``c`` doctors waits for ``n - c + 1`` service completions, each arriving at rate
  ``c / consult_time``, so the expected wait is ``(n - c + 1) x consult_time / c``.

Both are always at least one minute, never decrease when ``patients_ahead`` grows and never
increase when ``doctors_on_duty`` grows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_BASELINE_MIN = 1.0


def physics_baseline(frame: pd.DataFrame, kind: str = "simple",
                     default_consult_min: float = 12.5) -> pd.Series:
    """Baseline wait in minutes (always > 0). Missing consultation times use the default."""
    patients = frame["patients_ahead"].astype(float).clip(lower=0.0)
    doctors = frame["doctors_on_duty"].astype(float).clip(lower=1.0)
    consult = frame["avg_consult_min"].astype(float).fillna(default_consult_min).clip(lower=0.5)
    if kind == "simple":
        wait = np.maximum(patients, 1.0) * consult / doctors
    elif kind == "erlang":
        wait = np.maximum(patients - doctors + 1.0, 0.0) * consult / doctors
    else:
        raise ValueError(f"Unknown baseline kind: {kind!r} (use 'simple' or 'erlang')")
    return pd.Series(np.maximum(wait, MIN_BASELINE_MIN), index=frame.index, name="baseline_min")
