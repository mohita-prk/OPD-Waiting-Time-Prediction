"""Shared contracts between the three tracks.

Everything the owners hand to each other is defined here, so each track can be built and
tested against stand-ins (see ``opd.standins``) before the real parts exist.

    Mohita -> Harsh : build_features(df), physics_baseline(df), run_backtest(candidates, data)
    Harsh  -> Rohan : QuantileModel.predict_quantiles(X), Manifest (manifest.json)
    Rohan  -> Mohita: prediction_log and outcomes tables (columns below)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

import pandas as pd

QUANTILES: tuple[float, float, float] = (0.1, 0.5, 0.9)
QUANTILE_COLUMNS: tuple[str, str, str] = ("p10", "p50", "p90")

TABLE_PREDICTION_LOG = "prediction_log"
TABLE_OUTCOMES = "outcomes"
TABLE_ONLINE_STATE = "online_state"
TABLE_CONFORMAL_SCORES = "conformal_scores"
TABLE_SHADOW_LOG = "shadow_log"
TABLE_CONFORMAL_SCORES_V4 = "conformal_scores_v4"      # V4 profile only: version- and group-keyed log-scale scores

# Columns written by the API for every prediction (Rohan -> Mohita, Harsh)
PREDICTION_LOG_COLUMNS: tuple[str, ...] = (
    "request_id",
    "created_at",
    "inputs",  # JSON text of the validated request
    "wing",
    "p10",  # final range shown to the patient (after conformal + bias correction)
    "p50",
    "p90",
    "estimate",  # headline number
    "p10_raw",  # the model's own quantiles, before calibration; calibration learns from these
    "p50_raw",
    "p90_raw",
    "bias_minutes",  # per-wing online correction that was applied
    "model_version",
    "model_kind",
)
# Columns written by /feedback
OUTCOME_COLUMNS: tuple[str, ...] = ("request_id", "actual_wait_min", "created_at")


@runtime_checkable
class QuantileModel(Protocol):
    """A model that predicts waiting-time quantiles (minutes) from a feature frame."""

    def fit(self, features: pd.DataFrame, target: pd.Series) -> QuantileModel: ...

    def predict_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return a frame with columns p10, p50, p90 (minutes, > 0, p10 <= p50 <= p90)."""
        ...


@runtime_checkable
class Candidate(Protocol):
    """Something the backtest can score. It works on cleaned raw frames, not feature frames."""

    name: str
    has_interval: bool

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame | None) -> None: ...

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a frame with columns p10, p50, p90 (point models repeat p50)."""
        ...


@dataclass(frozen=True)
class Manifest:
    """Describes one deployable model. Written next to the model file as manifest.json."""

    version: str
    kind: str
    created_at: str
    artifact: str
    artifact_sha256: str
    data_sha256: str
    metrics: dict[str, float] = field(default_factory=dict)
    feature_ranges: dict[str, list[float]] = field(default_factory=dict)
    calibration: str | None = None
    fallback: str | None = None
    fallback_sha256: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    # Added in v3: the libraries the model was built with (joblib files are not portable across versions),
    # whether the promotion gate passed, and a hash of the calibration set that goes with the model.
    environment: dict[str, str] = field(default_factory=dict)
    gate_passed: bool | None = None
    calibration_sha256: str | None = None
    # Added in V4 (S2): the held-out predictions of the fallback GLM, so degraded mode has its OWN calibration
    # instead of borrowing the hybrid's. Optional: manifests written before V4 do not have it and still load.
    fallback_calibration: str | None = None
    # Added in V4 (S3): the exceedance model P(wait > t) (joblib) and its hash. Optional: older manifests load without them.
    exceedance: str | None = None
    exceedance_sha256: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        return cls(**json.loads(text))
