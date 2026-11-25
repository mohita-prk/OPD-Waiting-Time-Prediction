"""FastAPI application for OPD Pulse."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.logging_config import configure_json_logging
from app.api.model_loader import ChampionModel, load_champion
from app.api.schemas import PredictionRequest
from mp224.features import PERMITTED_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = configure_json_logging()

app = FastAPI(title="OPD Pulse", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_load_champion() -> None:
    app.state.champion = load_champion(PROJECT_ROOT)
    app.state.model_load_error = None


@app.get("/health")
def health() -> dict[str, str]:
    logger.info(
        "Health check",
        extra={"outcome": "success", "status_code": 200},
    )
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request) -> dict[str, float]:
    champion: ChampionModel | None = getattr(app.state, "champion", None)
    if champion is None:
        logger.error(
            "Prediction unavailable",
            extra={"outcome": "error", "status_code": 503},
        )
        raise HTTPException(status_code=503, detail="Champion model unavailable")

    frame = pd.DataFrame(
        [{field: getattr(payload, field) for field in PERMITTED_FEATURES}]
    )
    predicted = float(champion.pipeline.predict(frame)[0])
    if not np.isfinite(predicted):
        logger.error(
            "Prediction was not finite",
            extra={"outcome": "error", "status_code": 500},
        )
        raise HTTPException(status_code=500, detail="Prediction failed")

    logger.info(
        "Prediction completed",
        extra={
            "outcome": "success",
            "status_code": 200,
            "champion_version": champion.version,
            "prediction": predicted,
        },
    )
    return {"prediction": predicted}
