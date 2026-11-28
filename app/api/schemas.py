"""Request and response models for the OPD Pulse API (v2)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from opd.config import cached_config, is_v4
from opd.data.schema import HARD_RANGES, TARGET_RANGE_BY_DATASET
from opd.features.engineering import DEFAULT_CLINIC_TIMEZONE, today_local

Department = Literal["General", "Orthopaedics", "Paediatrics"]
Wing = Literal["Old Wing", "New Wing", "Annexe"]


SITE_PATTERN = r"^[A-Za-z0-9_.-]{1,40}$"


def _v4_config() -> dict | None:
    """The V4 configuration when the V4 profile is active (OPD_PROFILE=v4), else None. V3 behaviour needs none."""
    cfg = cached_config()
    return cfg if is_v4(cfg) else None


def _limits(name: str) -> dict[str, float]:
    low, high = HARD_RANGES[name]
    return {"ge": low, "le": high}


class PredictionRequest(BaseModel):
    """Current OPD conditions. Limits catch unit mistakes (for example a distance in metres)."""

    model_config = ConfigDict(extra="forbid")

    patients_ahead: int = Field(**_limits("patients_ahead"))
    doctors_on_duty: int = Field(**_limits("doctors_on_duty"))
    arrival_hour: int = Field(**_limits("arrival_hour"))
    avg_consult_min: float = Field(**_limits("avg_consult_min"))
    lab_tests_pending: int = Field(**_limits("lab_tests_pending"))
    distance_km: float = Field(**_limits("distance_km"))
    department: Department
    wing: Wing
    visit_date: date | None = Field(default=None, description="Defaults to today in the clinic's time zone")
    site: str = Field(default="default", pattern=SITE_PATTERN,
                      description="Clinic or site name; stored in the prediction log's inputs")

    @model_validator(mode="after")
    def _v4_rules(self) -> PredictionRequest:
        """V4 profile only: a distance above ``ranges.distance_km_api_max`` is refused (never rescaled) and the visit
        date must be within ``visit_date_window_days`` of today in the clinic time zone."""
        cfg = _v4_config()
        if cfg is None:
            return self
        limit = float(cfg["ranges"]["distance_km_api_max"])
        if self.distance_km > limit:
            raise ValueError(f"distance_km must be at most {limit:g} (kilometres, not metres)")
        if self.visit_date is not None:
            serving = cfg["serving"]
            today = today_local(serving.get("clinic_timezone", DEFAULT_CLINIC_TIMEZONE)).date()
            window = timedelta(days=int(serving["visit_date_window_days"]))
            if abs(self.visit_date - today) > window:
                raise ValueError(f"visit_date must be within {window.days} day(s) of today ({today.isoformat()})")
        return self


class Driver(BaseModel):
    key: str
    factor: str
    minutes: float


class WaitRange(BaseModel):
    low: float
    high: float
    confidence: float


class PredictionResponse(BaseModel):
    request_id: str
    estimate: float = Field(description="Headline wait in minutes (leans slightly cautious)")
    range: WaitRange
    median: float
    baseline_minutes: float | None = Field(description="Typical visit; drivers add to this")
    drivers: list[Driver]
    model_version: str
    model_kind: str
    status: str
    warnings: list[str]
    # V4 profile only (the route leaves unset fields out, so the V3 JSON is unchanged). Warnings stay a list of strings;
    # V4 adds the typed codes long_wait_likely, wide_range, stale_model, cold_start_unit, unvalidated_model and
    # exceedance_unavailable. ``exceedance`` holds P(wait > t) keyed gt_60, gt_120 and is None when the model has none.
    exceedance: dict[str, float] | None = Field(default=None, description="P(wait > t) by threshold, V4 only; null when unavailable")
    disclaimer: str | None = Field(default=None, description="Plain-language patient-facing note, V4 only")


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=8, max_length=64)
    # The schema allows the widest range (V4: 0-1440 minutes); the V3 profile narrows it to the original
    # HARD_RANGES wait limits (0.5-600) in the validator below, so V3 behaviour is unchanged.
    actual_wait_min: float = Field(ge=TARGET_RANGE_BY_DATASET["clinic"][0], le=TARGET_RANGE_BY_DATASET["clinic"][1])

    @model_validator(mode="after")
    def _v3_range(self) -> FeedbackRequest:
        if _v4_config() is None:
            low, high = TARGET_RANGE_BY_DATASET["v3_default"]
            if not low <= self.actual_wait_min <= high:
                raise ValueError(f"actual_wait_min must be between {low:g} and {high:g}")
        return self


class FeedbackResponse(BaseModel):
    request_id: str
    recorded: bool
    error_minutes: float
    wing_correction_minutes: float


# ---------------------------------------------------------------------------------------------- GET /monitor (V4, staff)
# Aggregates only: version, arm, group and unit names, counts and rates. No request ids, no inputs, no free text.
class MonitorAciState(BaseModel):
    alpha_t: float
    bound_hits: int
    at_bound: bool


class MonitorSliceMetrics(BaseModel):
    n: int
    status: str = Field(description="'ok', or 'insufficient evidence' when n is below the minimum (then no rate is shown)")
    coverage: float | None = None
    median_log_ratio: float | None = Field(default=None, description="median of log((estimate+1)/(actual+1)); > 0 = over-estimates")
    underestimation_rate: float | None = None


class MonitorGroup(MonitorSliceMetrics):
    group: str
    aci: MonitorAciState | None = None


class MonitorUnit(MonitorSliceMetrics):
    unit: str


class MonitorVersion(MonitorSliceMetrics):
    model_version: str
    arm: str
    path: str = Field(description="'primary' or 'fallback' (the GLM fallback is its own stream)")
    window_outcomes: int
    n_served: int
    n_with_outcome: int
    feedback_rate: float | None = None
    previous_underestimation_rate: float | None = None
    aci: MonitorAciState | None = None
    groups: list[MonitorGroup]
    units: list[MonitorUnit]


class MonitorModel(BaseModel):
    model_version: str
    created_at: str
    age_days: float
    stale: bool


class MonitorAlertSlice(BaseModel):
    model_version: str
    arm: str | None = None
    path: str | None = None
    level: str = Field(description="'model', 'version', 'group' or 'unit'")
    key: str | None = None


class MonitorAlert(BaseModel):
    code: str
    slice: MonitorAlertSlice
    n: int
    value: float | None = None
    threshold: float
    message: str


class MonitorResponse(BaseModel):
    profile: str
    generated_at: str
    thresholds: dict[str, float]
    versions: list[MonitorVersion]
    models: list[MonitorModel]
    alerts: list[MonitorAlert]
