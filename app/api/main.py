"""FastAPI application for OPD Pulse (v3).

    GET  /health    liveness: the process is up
    GET  /ready     readiness: a model is loaded (200 even when the database is down; the body says so)
    POST /predict   estimate, 80% range, explanation. Public (patient-facing); works without the database.
    POST /feedback  the real wait, for online correction and live accuracy       needs X-API-Key
    GET  /metrics   live accuracy from feedback                                 needs X-API-Key
    GET  /shadow    champion vs silent challenger                               needs X-API-Key
    GET  /model     what is deployed                                            needs X-API-Key
    GET  /monitor   V4 live metrics per version/group/unit and typed alerts     needs X-API-Key (V4 profile only)

Environment: DATABASE_URL, OPD_MODEL_DIR, OPD_SHADOW_DIR, OPD_OUTBOX (log records kept while the database is down),
OPD_ACTIVE_POINTER (atomic pointer to the live model directory; see opd.registry.rollback), and for the V4 profile
OPD_CHALLENGER_DIR + OPD_CHALLENGER_MODE (canary | shadow) + OPD_CANARY_PERCENT (default: config canary_percent) and
OPD_AUTO_ROLLBACK=1 (switch the canary off when the canary arm's coverage alert fires; never swaps the model),
OPD_API_KEY_SHA256 (comma-separated SHA-256 hex of valid keys), OPD_AUTH_DISABLED=1 (local development only),
OPD_ENABLE_DOCS=1 (serve /docs and /openapi.json), CORS_ORIGINS.

The prediction path never waits for the database: a background supervisor reconnects, refreshes the database status
and replays the outbox, and requests only read the result. Prediction logging beats prediction availability the
other way round: a failed log write goes to the outbox, never to the patient.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from app.api.lab import create_lab_router
from app.api.logging_config import configure_json_logging
from app.api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    MonitorResponse,
    PredictionRequest,
    PredictionResponse,
)
from opd.config import is_v4, load_config
from opd.registry import rollback
from opd.serving.live_monitor import live_metrics, v4_monitor
from opd.serving.outbox import Outbox
from opd.serving.pipeline import MODE_CANARY, MODE_SHADOW, FeedbackError, ServingPipeline
from opd.serving.shadow_report import shadow_report, shadow_report_v4
from opd.serving.store import Store

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = configure_json_logging()

RETRY_SECONDS = 5.0                                   # supervisor period: reconnect, ping, replay
AUTO_ROLLBACK_CHECK_SECONDS = 60.0                    # how often the supervisor looks at the canary (OPD_AUTO_ROLLBACK=1 only)
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
DATABASE_UNAVAILABLE = "Database unavailable"


# ------------------------------------------------------------------------------------------ configuration
def _database_url(cfg: dict) -> str:
    url = os.environ.get("DATABASE_URL") or cfg["serving"]["default_database_url"]
    if url.startswith("sqlite:///") and not Path(url.removeprefix("sqlite:///")).is_absolute() \
            and ":memory:" not in url:
        url = f"sqlite:///{(PROJECT_ROOT / url.removeprefix('sqlite:///')).as_posix()}"
    return url


def _connect_store(url: str) -> Store | None:
    try:
        return Store(url)
    except Exception as error:  # noqa: BLE001
        logger.warning(f"database not reachable: {error}")
        return None


def _active_pointer() -> Path | None:
    """The pointer file to follow: ``$OPD_ACTIVE_POINTER``; else ``models/active.json`` unless OPD_MODEL_DIR pins the
    directory. The file may not exist (then nothing changes: the configured model directory is loaded as before)."""
    explicit = os.environ.get("OPD_ACTIVE_POINTER")
    if explicit:
        return Path(explicit)
    if os.environ.get("OPD_MODEL_DIR"):
        return None
    return PROJECT_ROOT / rollback.DEFAULT_POINTER


def _model_dir(cfg: dict) -> Path:
    pointer = _active_pointer()
    if pointer is not None and pointer.is_file():
        try:
            return rollback.active_dir(pointer, PROJECT_ROOT)
        except rollback.RollbackError as error:        # a damaged pointer must not stop the API: use the configured model
            logger.error(f"active pointer ignored: {error}")
    return Path(os.environ.get("OPD_MODEL_DIR") or PROJECT_ROOT / cfg["serving"]["model_dir"])


def _challenger_settings() -> dict:
    """V4 canary/shadow settings from the environment; empty (no challenger) unless OPD_CHALLENGER_DIR is set."""
    directory = os.environ.get("OPD_CHALLENGER_DIR")
    if not directory:
        return {}
    mode = os.environ.get("OPD_CHALLENGER_MODE", MODE_CANARY).strip().lower()
    if mode not in (MODE_CANARY, MODE_SHADOW):
        logger.warning(f"OPD_CHALLENGER_MODE={mode!r} is not 'canary' or 'shadow'; no challenger")
        return {}
    percent = os.environ.get("OPD_CANARY_PERCENT")
    return {"challenger_dir": Path(directory), "challenger_mode": mode,
            "canary_percent": float(percent) if percent not in (None, "") else None}


def _shadow_dir(cfg: dict) -> Path:
    env = os.environ.get("OPD_SHADOW_DIR")
    return Path(env) if env else PROJECT_ROOT / cfg["serving"]["shadow_dir"]


def _outbox_path() -> Path:
    path = Path(os.environ.get("OPD_OUTBOX", "data/outbox.jsonl"))
    return path if path.is_absolute() else PROJECT_ROOT / path


# ----------------------------------------------------------------------------------------------- supervisor
def supervise_once(app: FastAPI) -> None:
    """One pass: finish a start that failed (model, database), refresh the database status, replay the outbox."""
    pipeline: ServingPipeline = app.state.pipeline
    try:
        if pipeline.reload_if_pointer_changed():       # an operator moved the active-model pointer
            logger.info(f"model switched: {pipeline.loaded.manifest.version}", extra={"outcome": pipeline.status})
    except Exception:  # noqa: BLE001 - a bad pointer or target must never stop the supervisor
        logger.exception("pointer reload failed")
    auto_rollback_pass(app)
    if pipeline.loaded is None:                        # the model retries on its own, whatever the database does
        pipeline.load()
        if pipeline.loaded is not None:
            logger.info(f"late model load complete: {pipeline.status}", extra={"outcome": pipeline.status})
    if pipeline.store is None:
        store = _connect_store(_database_url(app.state.cfg))
        if store is not None:
            pipeline.attach_store(store)
            logger.info("database connected after start")
        return
    if pipeline.store.ping():
        if not pipeline.db_ok:
            pipeline.db_ok = True
            pipeline._state = None
            logger.info("database is back")
        pipeline.replay_outbox()
    else:
        pipeline.db_ok = False


def model_created_at(pipeline: ServingPipeline) -> dict[str, str]:
    """``{version: created_at}`` of the champion and, when there is one, the challenger."""
    models = {pipeline.loaded.manifest.version: pipeline.loaded.manifest.created_at}
    if pipeline.challenger is not None:
        models[pipeline.challenger.loaded.manifest.version] = pipeline.challenger.loaded.manifest.created_at
    return models


def auto_rollback_pass(app: FastAPI, now: float | None = None) -> dict | None:
    """OPD_AUTO_ROLLBACK=1 only: at most once a minute, look at the canary arm. If its coverage alert fires the canary is
    switched off (``canary_enabled`` false in the pointer, and in this process) and the champion alone keeps serving. The
    active model is never swapped automatically; that stays ``python -m opd.cli.rollback --to previous``. Returns the result
    of ``auto_disable_canary_if_bad`` or None when nothing was checked."""
    pipeline: ServingPipeline = app.state.pipeline
    if os.environ.get(rollback.AUTO_ROLLBACK_ENV) != "1" or not is_v4(app.state.cfg):
        return None
    if (pipeline.loaded is None or pipeline.store is None or not pipeline.db_ok or pipeline.challenger is None
            or not pipeline.canary_enabled):
        return None
    now = time.monotonic() if now is None else now
    if now - getattr(app.state, "last_auto_check", -AUTO_ROLLBACK_CHECK_SECONDS) < AUTO_ROLLBACK_CHECK_SECONDS:
        return None
    app.state.last_auto_check = now
    try:
        result = rollback.auto_disable_canary_if_bad(
            lambda: v4_monitor(pipeline.store, app.state.cfg, model_created_at=model_created_at(pipeline)),
            pointer_file=_active_pointer(), default_active=pipeline.model_dir, root=PROJECT_ROOT)
    except Exception:  # noqa: BLE001
        logger.exception("auto canary check failed")
        return None
    if result["acted"]:
        pipeline.canary_enabled = False                  # takes effect now; the pointer keeps it off after a restart
        logger.warning(f"CANARY DISABLED: {result['reason']}")
    return result


class Supervisor(threading.Thread):
    def __init__(self, app: FastAPI):
        super().__init__(name="opd-supervisor", daemon=True)
        self.app = app
        self.stop_event = threading.Event()

    def run(self) -> None:
        while not self.stop_event.wait(RETRY_SECONDS):
            try:
                supervise_once(self.app)
            except Exception:  # noqa: BLE001 - the supervisor must never die
                logger.exception("supervisor pass failed")


# ------------------------------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config(PROJECT_ROOT)
    app.state.cfg = cfg
    store = _connect_store(_database_url(cfg))
    pipeline = ServingPipeline(cfg, store, _model_dir(cfg), _shadow_dir(cfg), Outbox(_outbox_path()),
                               active_pointer=_active_pointer(), **(_challenger_settings() if is_v4(cfg) else {}))
    pipeline.load()
    pipeline.replay_outbox()
    app.state.pipeline = pipeline
    supervisor = Supervisor(app)
    app.state.supervisor = supervisor
    supervisor.start()
    logger.info(f"startup complete: model {pipeline.status}, database {pipeline.database_status()}",
                extra={"outcome": pipeline.status})
    yield
    supervisor.stop_event.set()
    supervisor.join(timeout=5)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Staff endpoints need a key. Only the SHA-256 of each valid key is configured; keys are compared in
    constant time. With no keys configured every request is refused unless OPD_AUTH_DISABLED=1 (local use)."""
    if os.environ.get("OPD_AUTH_DISABLED") == "1":
        return
    valid = [h.strip().lower() for h in os.environ.get("OPD_API_KEY_SHA256", "").split(",") if h.strip()]
    if not valid or not x_api_key:
        raise HTTPException(status_code=401, detail="API key required")
    digest = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
    matched = False
    for candidate in valid:                            # no early exit: every hash is compared
        matched |= hmac.compare_digest(digest, candidate)
    if not matched:
        raise HTTPException(status_code=401, detail="API key required")


def create_app() -> FastAPI:
    docs = os.environ.get("OPD_ENABLE_DOCS") == "1"
    application = FastAPI(title="OPD Pulse", version="3.0", lifespan=lifespan,
                          docs_url="/docs" if docs else None, redoc_url=None,
                          openapi_url="/openapi.json" if docs else None)
    origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        supplied = request.headers.get("X-Request-ID", "")
        # the id becomes a database key and a log field: accept only a plain token, otherwise make one
        request_id = supplied if REQUEST_ID_PATTERN.fullmatch(supplied) else uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        if request.url.path not in ("/health", "/ready"):
            logger.info("request", extra={
                "request_id": request_id, "method": request.method, "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round((time.perf_counter() - start) * 1000, 1)})
        return response

    def pipeline_of(request: Request) -> ServingPipeline:
        pipeline: ServingPipeline | None = getattr(request.app.state, "pipeline", None)
        if pipeline is None or not pipeline.ready:
            raise HTTPException(status_code=503, detail="Model unavailable")
        return pipeline

    def database_pipeline(request: Request) -> ServingPipeline:
        pipeline = pipeline_of(request)
        if pipeline.store is None or not pipeline.db_ok:
            raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE)
        return pipeline

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def ready(request: Request) -> dict[str, str]:
        pipeline: ServingPipeline | None = getattr(request.app.state, "pipeline", None)
        if pipeline is None or not pipeline.ready:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return {"status": pipeline.status, "model_version": pipeline.loaded.manifest.version,
                "database": pipeline.database_status()}

    @application.post("/predict", response_model=PredictionResponse, response_model_exclude_unset=True)
    def predict(payload: PredictionRequest, request: Request, background: BackgroundTasks) -> dict:
        pipeline = pipeline_of(request)
        deferred: list = []
        try:
            result = pipeline.predict(payload.model_dump(), request.state.request_id, defer=deferred)
        except Exception:
            logger.exception("prediction failed", extra={"request_id": request.state.request_id})
            raise HTTPException(status_code=500, detail="Prediction failed") from None
        for task in deferred:                  # the silent shadow model runs after the response is sent
            background.add_task(task)
        logger.info("prediction", extra={
            "request_id": result["request_id"], "model_version": result["model_version"],
            "model_kind": result["model_kind"], "estimate": result["estimate"], "outcome": "success"})
        return result

    @application.post("/feedback", response_model=FeedbackResponse, dependencies=[Depends(require_api_key)])
    def feedback(payload: FeedbackRequest, request: Request) -> dict:
        pipeline = pipeline_of(request)
        try:
            return pipeline.feedback(payload.request_id, payload.actual_wait_min)
        except FeedbackError as error:
            raise HTTPException(status_code=error.code, detail=str(error)) from None

    @application.get("/metrics", dependencies=[Depends(require_api_key)])
    def metrics(request: Request) -> dict:
        pipeline = database_pipeline(request)
        try:
            return live_metrics(pipeline.store, request.app.state.cfg)
        except SQLAlchemyError:
            pipeline.db_ok = False
            raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE) from None

    @application.get("/monitor", response_model=MonitorResponse, dependencies=[Depends(require_api_key)])
    def monitor(request: Request) -> dict:
        """V4 live metrics (per model version, calibration group and unit) and typed alerts. Aggregates only."""
        if not is_v4(request.app.state.cfg):
            raise HTTPException(status_code=404, detail="Monitor is available under the V4 profile")
        pipeline = database_pipeline(request)
        try:
            return v4_monitor(pipeline.store, request.app.state.cfg, model_created_at=model_created_at(pipeline))
        except SQLAlchemyError:
            pipeline.db_ok = False
            raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE) from None

    @application.get("/shadow", dependencies=[Depends(require_api_key)])
    def shadow(request: Request) -> dict:
        pipeline = database_pipeline(request)
        try:
            if is_v4(request.app.state.cfg):
                return {**shadow_report(pipeline.store), "paired": shadow_report_v4(pipeline.store, request.app.state.cfg)}
            return shadow_report(pipeline.store)
        except SQLAlchemyError:
            pipeline.db_ok = False
            raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE) from None

    @application.get("/model", dependencies=[Depends(require_api_key)])
    def model_info(request: Request) -> dict:
        pipeline = pipeline_of(request)
        manifest = pipeline.loaded.manifest
        return {"status": pipeline.status, "version": manifest.version, "kind": manifest.kind,
                "created_at": manifest.created_at, "data_sha256": manifest.data_sha256,
                "metrics": manifest.metrics, "feature_ranges": manifest.feature_ranges,
                "shadow": pipeline.shadow[1].version if pipeline.shadow else None,
                "conformal_margin_minutes": pipeline.online_state_or_fallback()[1],
                "database": pipeline.database_status()}

    application.include_router(create_lab_router(pipeline_of, require_api_key))   # /lab/*: staff key, isolated session

    return application


app = create_app()
