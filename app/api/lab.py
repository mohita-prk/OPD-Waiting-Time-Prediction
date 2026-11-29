"""Lab routes of the hospital interface (all behind the staff key). Stateless: every answer is recomputed from the
parameters and the seed, in an isolated ``LabSession`` that never touches the production database or model state.

    GET  /lab/config    controls, limits, labels, which real data files are available
    GET  /lab/real      the outputs panel on the project's out-of-time rolling backtest
    POST /lab/random    generate random data from 8 controls, score it, outputs panel + warnings
    POST /lab/simulate  the user's own hospital: history, forecast days, rolling, reveal, doctors +-1 action
    POST /lab/csv       the panel table of either tab as text/csv
    POST /lab/monitor   drift, segments, bootstrap, champion vs challenger, retrain decision, verdict (real | random | simulate)
    POST /lab/monitor/report   the monitor block of the same request as a downloadable JSON file
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from opd.config import is_v4
from opd.data.schema import TARGET
from opd.lab.config import load_lab_config
from opd.lab.generate import advanced_fixed_values, generate
from opd.lab.monitor import (
    ChallengerUnavailable,
    build_monitor,
    early_reference,
    health,
    random_frame,
    real_frame,
    score_pair,
    simulate_frame,
)
from opd.lab.panel import build_panel, frame_hash, run_id, table_csv, with_run
from opd.lab.session import REQUEST_FIELDS, LabSession
from opd.lab.simulate import simulate, validate_params
from opd.serving.pipeline import ServingPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKTEST_PATH = PROJECT_ROOT / "results" / "benchmarks" / "benchmark_predictions.csv"   # replaced in tests
LAB = load_lab_config()
# Where the cleaned history lives, in order (config/lab.yaml ``reference_dirs``). The first is a checkout's data/processed
# (``PROCESSED_DIR``, replaced in tests); the others are the image's copy, because /app/data is mounted over at run time.
PROCESSED_DIR = PROJECT_ROOT / LAB["reference_dirs"][0]
FALLBACK_REFERENCE_DIRS = [PROJECT_ROOT / name for name in LAB["reference_dirs"][1:]]
_C = LAB["controls"]
_S = LAB["simulate"]["controls"]
REFERENCE_COLUMNS = ["record_id", "date", "patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min",
                     "lab_tests_pending", "distance_km", "department", "wing", "wait_min"]
LATENCY_NOTE = ("Timing only: the deployed model was run on {n} of these rows to time it. The accuracy numbers on this "
                "page come only from the stored out-of-time backtest predictions, never from this scoring.")
LATENCY_NOTE_RANDOM = "Timing of the deployed model's predict path over every generated row."
NO_REFERENCE = ("Reference history (data/processed) is not bundled: the 'new wing' split and the evidence-strength "
                "segments count no earlier rows, so most rows read as new or weak.")


def _field(name: str):
    spec = _C[name]
    return Field(spec["default"], ge=spec["min"], le=spec["max"], description=spec["help"])


class RandomBody(BaseModel):
    """The 8 controls, bounded by ``config/lab.yaml`` (a value beyond a bound is a 422)."""

    model_config = ConfigDict(extra="forbid")

    rows: int = _field("rows")
    avg_queue: int = _field("avg_queue")
    noise_sd: float = _field("noise_sd")
    surge_share: float = _field("surge_share")
    doctors_mean: int = _field("doctors_mean")
    wings: int = _field("wings")
    avg_consult: float = _field("avg_consult")
    seed: int = _field("seed")


def _sim_field(name: str):
    spec = _S[name]
    return Field(spec["default"], ge=spec["min"], le=spec["max"], description=spec["help"])


class SimulateBody(BaseModel):
    """The user's hospital, bounded by ``config/lab.yaml`` (a value beyond a bound is a 422)."""

    model_config = ConfigDict(extra="forbid")

    doctors: int = _sim_field("doctors")
    wings: int = _sim_field("wings")
    patients_per_day: int = _sim_field("patients_per_day")
    avg_consult: float = _sim_field("avg_consult")
    preset: Literal["calm", "busy", "surge", "new_wing_opens"] = LAB["simulate"]["default_preset"]
    history_days: int = _sim_field("history_days")
    horizon_days: int = _sim_field("horizon_days")
    days: list[int] | None = Field(None, description="Forecast days to chart and judge (default: all of 1..horizon_days).")
    rolling: bool = False
    reveal: bool = False
    seed: int = _sim_field("seed")


_MONITOR_ROWS_MAX = LAB["limits"]["monitor_rows_max"]


class MonitorRandom(BaseModel):
    """The random controls of the monitor (the 8th control, the seed, is the request's ``seed``). ``rows`` is capped lower
    than on the random tab because every row is scored by BOTH the champion and the challenger."""

    model_config = ConfigDict(extra="forbid")

    rows: int = Field(_C["rows"]["default"], ge=_C["rows"]["min"], le=_MONITOR_ROWS_MAX, description=_C["rows"]["help"])
    avg_queue: int = _field("avg_queue")
    noise_sd: float = _field("noise_sd")
    surge_share: float = _field("surge_share")
    doctors_mean: int = _field("doctors_mean")
    wings: int = _field("wings")
    avg_consult: float = _field("avg_consult")


class MonitorSimulate(BaseModel):
    """The simulated hospital of the monitor (the fields of /lab/simulate that shape the data; days, rolling and reveal do
    not apply: every forecast day is judged against its truth). patients_per_day x horizon_days is capped."""

    model_config = ConfigDict(extra="forbid")

    doctors: int = _sim_field("doctors")
    wings: int = _sim_field("wings")
    patients_per_day: int = _sim_field("patients_per_day")
    avg_consult: float = _sim_field("avg_consult")
    preset: Literal["calm", "busy", "surge", "new_wing_opens"] = LAB["simulate"]["default_preset"]
    history_days: int = _sim_field("history_days")
    horizon_days: int = _sim_field("horizon_days")

    @model_validator(mode="after")
    def _work_cap(self) -> "MonitorSimulate":
        work = self.patients_per_day * self.horizon_days
        if work > _MONITOR_ROWS_MAX:
            raise ValueError(f"patients_per_day x horizon_days = {work}; at most {_MONITOR_ROWS_MAX} rows can be monitored "
                             f"(each is scored by two models)")
        return self


class MonitorBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["real", "random", "simulate"] = "real"
    random: MonitorRandom | None = None
    simulate: MonitorSimulate | None = None
    seed: int = Field(LAB["monitor"]["default_seed"], ge=_C["seed"]["min"], le=_C["seed"]["max"],
                      description=_C["seed"]["help"])


class CsvBody(RandomBody):
    """``/lab/csv``: the same controls as ``/lab/random``, or just ``{"tab": "real"}``."""

    tab: Literal["real", "random"] = "random"


# ------------------------------------------------------------------------------------------------- real data
def _unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}


def _read_backtest() -> tuple[pd.DataFrame | None, str | None]:
    """``(frame, reason)``: the stored backtest predictions of the real tab's candidate, or None with the reason."""
    if not BACKTEST_PATH.is_file():
        return None, "The stored backtest predictions (results/benchmarks/benchmark_predictions.csv) are not bundled."
    try:
        data = pd.read_csv(BACKTEST_PATH)
        frame = data[data["candidate"] == LAB["real"]["candidate"]].drop(columns=["candidate", "window"], errors="ignore")
        needed = {"record_id", "date", "wing", "department", "patients_ahead", "actual", "p10", "p50", "p90", "estimate"}
        if frame.empty or not needed <= set(frame.columns):
            return None, f"The backtest file has no usable rows for candidate {LAB['real']['candidate']}."
    except Exception as error:  # noqa: BLE001 - a broken file is reported, never a 500
        return None, f"The backtest file could not be read ({type(error).__name__})."
    frame = frame.reset_index(drop=True)
    frame["source"] = LAB["real"]["source"]
    return frame, None


def _reference_files() -> list[Path]:
    """The ``*.csv`` files of the first directory of ``reference_dirs`` that has any (a missing directory is skipped)."""
    for directory in [PROCESSED_DIR, *FALLBACK_REFERENCE_DIRS]:
        files = sorted(directory.glob("*.csv")) if directory.is_dir() else []
        if files:
            return files
    return []


def _read_reference() -> tuple[pd.DataFrame | None, str | None]:
    """``(frame, reason)``: the project's cleaned rows (``data/processed/*.csv``) used for history and evidence counts."""
    files = _reference_files()
    if not files:
        return None, "The reference history (data/processed/*.csv) is not bundled."
    try:
        parts = [pd.read_csv(f).reindex(columns=REFERENCE_COLUMNS) for f in files]
        frame = pd.concat(parts, ignore_index=True).drop_duplicates("record_id").dropna(subset=["date", "wing", "department"])
    except Exception as error:  # noqa: BLE001
        return None, f"The reference history could not be read ({type(error).__name__})."
    frame["source"] = LAB["real"]["source"]
    return frame, None


def _availability() -> dict:
    return {"real_backtest": _unavailable(reason) if (reason := _read_backtest()[1]) else {"available": True, "reason": None},
            "reference": _unavailable(reason) if (reason := _read_reference()[1]) else {"available": True, "reason": None}}


def _real_latency(pipeline: ServingPipeline, frame: pd.DataFrame, reference: pd.DataFrame | None) -> dict | None:
    """Time ``predict`` on up to ``latency_sample`` backtest rows (their other inputs come from the reference rows).
    The scored predictions are discarded: only the timing is used."""
    if reference is None:
        return None
    sample = frame[["record_id", "date"]].merge(reference.drop(columns=["date", "source"]), on="record_id", how="inner")
    sample = sample.dropna(subset=list(REQUEST_FIELDS))
    if sample.empty:
        return None
    limit = LAB["limits"]["latency_sample"]
    if len(sample) > limit:
        sample = sample.iloc[np.unique(np.linspace(0, len(sample) - 1, limit).round().astype(int))]
    with LabSession(pipeline) as session:
        session.score(sample)
        timing = session.latency()
    return {**timing, "note": LATENCY_NOTE.format(n=timing["n"])}


def _real_panel(pipeline: ServingPipeline) -> dict:
    frame, reason = _read_backtest()
    if frame is None:
        raise HTTPException(status_code=404, detail=reason)
    reference, reference_reason = _read_reference()
    panel = build_panel(frame, source=LAB["real"]["source"], label=LAB["labels"]["real"], reference=reference, cfg=LAB)
    panel["latency"] = _real_latency(pipeline, frame, reference)
    params = {"tab": "real", "candidate": LAB["real"]["candidate"]}
    with_run(panel, params, None, pipeline.loaded.manifest.version, frame_hash(frame))
    return {"panel": panel, "label": panel["label"], "warnings": [NO_REFERENCE] if reference_reason else [],
            "run": panel["run"]}


# ----------------------------------------------------------------------------------------------- random data
def _random_panel(pipeline: ServingPipeline, body: RandomBody) -> dict:
    controls = body.model_dump(exclude={"tab"})
    try:
        frame, warnings = generate(controls, lab_cfg=LAB)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    with LabSession(pipeline) as session:
        scored = session.score(frame)
        timing = session.latency()
    scored = scored.rename(columns={TARGET: "actual"})
    panel = build_panel(scored, source=LAB["generation"]["source"], label=LAB["labels"]["random"], reference=None, cfg=LAB)
    panel["latency"] = {**timing, "note": LATENCY_NOTE_RANDOM}
    with_run(panel, {"tab": "random", **controls}, controls["seed"], pipeline.loaded.manifest.version, frame_hash(frame))
    return {"panel": panel, "label": panel["label"], "warnings": warnings, "run": panel["run"],
            "advanced": advanced_fixed_values()}


# -------------------------------------------------------------------------------------- simulate my hospital
def _simulate(pipeline: ServingPipeline, body: SimulateBody) -> dict:
    try:
        return simulate(pipeline, body.model_dump(), lab_cfg=LAB)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None


# ------------------------------------------------------------------------------------------------------ monitor
MONITOR_NOTE_SYNTHETIC = ("The reference rows (early months of the project's real history) are real; the current rows are "
                          "synthetic, so drift here describes the chosen settings against that history, not a real clinic.")
MONITOR_NOTE_REAL = ("Both models are the stored out-of-time backtest candidates ({champion} and {challenger}); nothing is scored "
                     "again. The challenger here is the backtest's {challenger} candidate, not models/challenger.")


def _read_backtest_all() -> tuple[pd.DataFrame | None, str | None]:
    """The whole stored backtest (every candidate), or None with the reason."""
    if not BACKTEST_PATH.is_file():
        return None, "The stored backtest predictions (results/benchmarks/benchmark_predictions.csv) are not bundled."
    try:
        return pd.read_csv(BACKTEST_PATH), None
    except Exception as error:  # noqa: BLE001 - a broken file is reported, never a 500
        return None, f"The backtest file could not be read ({type(error).__name__})."


def _challenger_dir(pipeline: ServingPipeline) -> Path:
    """The challenger model folder. In order: the configured challenger (OPD_CHALLENGER_DIR, V4), the shadow folder (the
    pipeline's, else the one named in the config); a candidate counts only if it exists and holds a manifest.json. If none
    does, the sibling of the champion folder with 'champion' replaced by 'challenger' in its name (champion_v4 ->
    challenger_v4: the image ships both, though no deployment sets a variable for it). If that fails too, the first
    candidate is returned and scoring reports a readable 404."""
    candidates = [pipeline.challenger_dir, pipeline.shadow_dir, PROJECT_ROOT / pipeline.cfg["serving"]["shadow_dir"]]
    candidates = [path for path in candidates if path]
    for path in candidates:
        if (path / "manifest.json").is_file():
            return path
    champion = Path(pipeline.model_dir)
    sibling = champion.with_name(champion.name.replace("champion", "challenger"))
    if sibling != champion and (sibling / "manifest.json").is_file():
        return sibling
    return candidates[0]


def _monitor(pipeline: ServingPipeline, body: MonitorBody) -> dict:
    cfg, mon = pipeline.cfg, LAB["monitor"]
    reference_full, reference_reason = _read_reference()
    early = early_reference(reference_full, mon["reference_months"])
    champion, challenger = LAB["real"]["candidate"], mon["challenger_candidate"]
    version = pipeline.loaded.manifest.version
    warnings: list[str] = [reference_reason] if reference_reason else []
    facts, params, versions = None, {"tab": "monitor", "source": body.source}, {"champion": version}
    if body.source == "real":
        backtest, reason = _read_backtest_all()
        if backtest is None:
            raise HTTPException(status_code=404, detail=reason)
        try:
            frame = real_frame(backtest, reference_full, champion, challenger, LAB["real"]["source"])
        except ValueError as error:
            raise HTTPException(status_code=404, detail=str(error)) from None
        panel_source, label, history, panel_reference = LAB["real"]["source"], LAB["labels"]["real"], reference_full, reference_full
        notes = [MONITOR_NOTE_REAL.format(champion=champion, challenger=challenger)]
        params.update(champion=champion, challenger=challenger)
        versions = {"champion": f"{champion} (stored backtest)", "challenger": f"{challenger} (stored backtest)"}
        data_hash = frame_hash(frame)
        scored = frame
    else:
        label, history, panel_reference, notes = LAB["labels"]["random"], None, None, [MONITOR_NOTE_SYNTHETIC]
        try:
            if body.source == "random":
                controls = {**(body.random or MonitorRandom()).model_dump(), "seed": body.seed}
                frame, gen_warnings = random_frame(controls, LAB)
                panel_source = LAB["generation"]["source"]
                params.update(controls)
            else:
                sim = {**(body.simulate or MonitorSimulate()).model_dump(), "seed": body.seed}
                frame, gen_warnings = simulate_frame(validate_params(sim, LAB), LAB)
                panel_source = LAB["simulate"]["source"]
                params.update(sim)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        warnings += gen_warnings
        data_hash = frame_hash(frame)
        try:
            scored, facts = score_pair(pipeline, _challenger_dir(pipeline), frame)
        except ChallengerUnavailable as error:
            raise HTTPException(status_code=404, detail=str(error)) from None
        except ValueError as error:
            raise HTTPException(status_code=503, detail=str(error)) from None
        versions["challenger"] = facts["challenger_health"]["model_version"]
        params["challenger_version"] = versions["challenger"]
        if facts["champion_errors"] or facts["challenger_errors"]:
            warnings.append(f"{facts['champion_errors']} row(s) raised in the champion and {facts['challenger_errors']} in the "
                            f"challenger; they are left out and counted in the error rate.")
    run = run_id(params, body.seed, version, data_hash)
    monitor = build_monitor(scored, cfg=cfg, lab_cfg=LAB, reference=early, history=history, facts=facts,
                            serving_health=health(pipeline), versions=versions, run_id=run, source=body.source, notes=notes)
    panel = build_panel(scored, source=panel_source, label=label, reference=panel_reference, cfg=LAB)
    ops = monitor["operational"]
    panel["drift"] = {key: monitor[key] for key in ("data_drift", "target_drift", "concept_drift")}
    panel["champion"] = monitor["champion_challenger"]
    panel["latency"] = None if not ops["latency"] else {
        **ops["latency"], "challenger": ops["challenger_latency"],
        "note": "Timing of the champion's predict path over every monitored row (the challenger's is shown beside it)."}
    with_run(panel, params, body.seed, version, data_hash)
    return {"panel": panel, "label": label, "warnings": warnings, "run": panel["run"], "monitor": monitor}


def create_lab_router(get_pipeline: Callable[..., ServingPipeline], require_api_key: Callable[..., None]) -> APIRouter:
    router = APIRouter(prefix="/lab", tags=["lab"], dependencies=[Depends(require_api_key)])
    Served = Annotated[ServingPipeline, Depends(get_pipeline)]      # the live pipeline: only its model directory is used

    @router.get("/config")
    def lab_config(request: Request) -> dict:      # needs no loaded model: the pipeline object always exists, its cfg names the profile
        profile = "v4" if is_v4(request.app.state.pipeline.cfg) else "v3"
        return {
            "timing": {"seconds_per_predict": LAB["timing"]["seconds_per_predict"][profile], "profile": profile},
            "controls": [{"name": name, **spec} for name, spec in _C.items()],
            "limits": LAB["limits"], "classes": LAB["classes"], "labels": LAB["labels"],
            "advanced": advanced_fixed_values(), "data": _availability(),
            "simulate": {"controls": [{"name": name, **spec} for name, spec in _S.items()],
                         "presets": [{"id": key, **spec} for key, spec in LAB["simulate"]["presets"].items()],
                         "default_preset": LAB["simulate"]["default_preset"], "over_minutes": LAB["simulate"]["over_minutes"],
                         "sim_rows_max": LAB["limits"]["sim_rows_max"], "action_sample": LAB["limits"]["action_sample"]},
            "monitor": {"rows_max": LAB["limits"]["monitor_rows_max"], "segment_min_n": LAB["limits"]["segment_min_n"],
                        "segment_flag_ratio": LAB["monitor"]["segment_flag_ratio"],
                        "reference_months": LAB["monitor"]["reference_months"],
                        "default_seed": LAB["monitor"]["default_seed"]},
        }

    @router.get("/real")
    def lab_real(pipeline: Served) -> dict:
        return _real_panel(pipeline)

    @router.post("/random")
    def lab_random(body: RandomBody, pipeline: Served) -> dict:
        return _random_panel(pipeline, body)

    @router.post("/simulate")
    def lab_simulate(body: SimulateBody, pipeline: Served) -> dict:
        return _simulate(pipeline, body)

    @router.post("/monitor")
    def lab_monitor(body: MonitorBody, pipeline: Served) -> dict:
        return _monitor(pipeline, body)

    @router.post("/monitor/report")
    def lab_monitor_report(body: MonitorBody, pipeline: Served) -> Response:
        result = _monitor(pipeline, body)
        content = json.dumps(result["monitor"], indent=2, allow_nan=False)
        return Response(content=content, media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="opd-lab-monitor-{result["run"]["run_id"]}.json"'})

    @router.post("/csv")
    def lab_csv(body: CsvBody, pipeline: Served) -> Response:
        result = _real_panel(pipeline) if body.tab == "real" else _random_panel(pipeline, body)
        run = result["run"]["run_id"]
        return Response(content=table_csv(result["panel"]), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="opd-lab-{body.tab}-{run}.csv"'})

    return router
