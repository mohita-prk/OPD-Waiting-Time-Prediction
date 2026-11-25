"""Request schemas for the OPD Pulse API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


Department = Literal["General", "Orthopaedics", "Paediatrics"]
Wing = Literal["Old Wing", "New Wing", "Annexe"]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patients_ahead: int = Field(ge=0, le=150)
    doctors_on_duty: int = Field(ge=0)
    arrival_hour: int = Field(ge=0, le=23)
    avg_consult_min: float = Field(ge=0)
    lab_tests_pending: int = Field(ge=0)
    distance_km: float = Field(ge=0)
    department: Department
    wing: Wing
