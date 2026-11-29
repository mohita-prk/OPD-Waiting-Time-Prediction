"""Everything between a validated request and the response, plus learning from feedback.

    request -> cleaning -> features -> model quantiles -> per-wing bias -> conformal range
            -> headline estimate -> explanation -> log (and shadow model, silently)

The model is loaded from a directory (``manifest.json`` + model file), never from the code or a
registry service, so a new model ships without rebuilding the container. If the main model file
is missing or fails its hash check the pipeline starts in *degraded* mode on the Gamma GLM
fallback; if even that is unavailable the API reports "not ready" instead of guessing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from opd.calibration.combine import combine
from opd.calibration.conformal import ConformalCQR, conformity_scores
from opd.calibration.hierarchy import (
    SUPPORT_IN,
    SUPPORT_OUT,
    hierarchical_offset,
    level_keys,
    scale_chain_of,
    split_residual,
)
from opd.calibration.mondrian import (
    POOLED_GROUP,
    LogCQR,
    MondrianCQR,
    clinic_group,
    v4_calibration_config,
)
from opd.calibration.shrinkage import (
    apply_offset,
    apply_offset_minutes,
    clinic_unit,
    log_residual,
    shrinkage_factor,
    to_log,
    unit_offset,
)
from opd.config import is_v4, project_root
from opd.data.cleaning import build_cleaning_pipeline
from opd.data.schema import NUMERIC_FEATURES, RAW_FEATURES
from opd.explain.drivers import explain_median
from opd.features.engineering import DEFAULT_CLINIC_TIMEZONE, build_features, today_local
from opd.interfaces import Manifest
from opd.models.exceedance import threshold_key
from opd.models.glm_fallback import GuardedModel
from opd.models.hybrid import HybridModel
from opd.registry import manifest as manifest_io
from opd.registry import rollback as rollback_io
from opd.serving.outbox import Outbox
from opd.serving.store import DuplicateOutcome, Store, parse_iso

log = logging.getLogger("opd-pulse-api")


DEGRADED_WARNING = "correction data unavailable; range may be less accurate"
FALLBACK_UNCALIBRATED_WARNING = "fallback_uncalibrated"     # V4: the fallback GLM has no calibration set of its own
# V4 typed warning codes (the warning string IS the code) and the patient-facing text
WARN_LONG_WAIT = "long_wait_likely"
WARN_WIDE_RANGE = "wide_range"
WARN_STALE = "stale_model"
WARN_COLD_START = "cold_start_unit"
WARN_UNVALIDATED = "unvalidated_model"
WARN_EXCEEDANCE_UNAVAILABLE = "exceedance_unavailable"
WARN_OFFSETS_DISABLED = "offsets_disabled"             # V4: no frozen r is configured, so unit offsets are 0 (S4)
PATIENT_DISCLAIMER = "Estimate, not a guarantee. Urgent cases are seen first, so your wait can be longer."
FALLBACK_KIND = "glm_fallback"
PATH_FALLBACK = "fallback"
PATH_FALLBACK_UNCALIBRATED = "fallback_uncalibrated"
ARM_CHAMPION, ARM_CHALLENGER = "champion", "challenger"     # V4 canary / shadow arms (logged in the v4_output JSON)

WING_BIAS_SHRINK_N0 = 10
"""Pseudo-count of the V4 wing-correction shrinkage: the applied correction is ``stored * n / (n + N0)``, ``n`` = outcomes
seen for that wing (weight 0 at n = 0, 0.5 at n = N0, 0.91 at n = 100, tending to 1).

A SERVING SAFEGUARD added after the container tests. It is NOT pre-registered and NOT part of the final evaluation: the V4
evaluation code does not use the serving wing correction at all. Why: the online correction is an EWMA (lambda 0.1) whose
first outcome has weight ``max(lambda, 1/(n+1)) = 1``, capped at +-60 minutes, so ONE feedback of 0 minutes on an empty
database set the wing's correction to the cap and the next estimate fell from 66.1 to 0.3 minutes. With the shrinkage the
first outcome moves the estimate by at most ``cap / (1 + N0)`` = about 5.5 minutes; a wing with many outcomes is applied
almost in full, so a real, persistent shift (the New Wing jump) is still followed.

Interaction with the S4 unit offsets (``opd.calibration.shrinkage``), stated plainly: both correct a level shift of the
median (the wing correction in minutes, the unit offset as a log factor applied after it) and both are now shrunk toward 0
when there is little data (the offset by k = n/(n + r), the wing correction by n/(n + N0)). The wing correction is estimated
from the residual of the RAW median; the unit offset is estimated from the residual of the median AFTER the applied
(shrunk) wing correction, so the offset learns part of what the shrinkage leaves uncorrected. Early on the combined
correction is therefore smaller than the full shift; for a persistent shift the two together tend toward it and can
overshoot it a little. The two are not tuned jointly. Stored state, the V3 path and the evaluation are unchanged.
"""


_HIER_OFF = {"enabled": False, "r": 0.0, "sigma": 0.0, "kappa_s": 0.0, "c": 0.0}


def _support_key(group: str) -> str:
    """A stored score's group as a scale key: keys written by the hierarchy start with the support flag; an older
    ``department|wing`` key (the same model version served before the flag was turned on) counts as in-support."""
    ok = group == POOLED_GROUP or group.split("|", 1)[0] in (SUPPORT_IN, SUPPORT_OUT)
    return group if ok else f"{SUPPORT_IN}|{group}"


def wing_bias_weight(n: int, n0: int = WING_BIAS_SHRINK_N0) -> float:
    """Shrinkage weight ``n / (n + n0)`` of the stored wing correction (V4 profile only). 0 for no outcomes, rising to 1."""
    return n / (n + n0) if n > 0 else 0.0

MODE_CANARY, MODE_SHADOW = "canary", "shadow"


def range_is_wide(low: float, high: float, ratio: float) -> bool:
    """High/low at or above ``ratio``; the low end is clipped at 1 minute so a range starting at 0 does not divide by 0."""
    return high / max(low, 1.0) >= ratio


def model_is_stale(created_at: str, now: datetime, max_age_days: float) -> bool:
    """The manifest's ``created_at`` is MORE than ``max_age_days`` days before ``now``."""
    return (now - parse_iso(created_at)).total_seconds() > max_age_days * 86400.0


def resolve_shrinkage_r(v4_cfg: dict, serving: dict, manifest: Manifest | None = None) -> tuple[float, str | None]:
    """``(r, source)``: the frozen variance-component ratio r = tau^2/sigma^2 for the unit offsets (S4).

    Order: a number in ``config/v4/calibration.yaml`` ``shrinkage.r_tau2_over_sigma2``; else the JSON file that the serving
    config key ``shrinkage_r_file`` (or a manifest attribute of the same name) points to (``results/v4/shrinkage_r.json``,
    relative to the project root, field ``r``). Neither: ``(0.0, None)``, i.e. offsets are disabled (offset 0 everywhere).
    A broken pointer raises: the caller logs it and serves with offsets disabled rather than guessing a value.
    """
    configured = (v4_cfg.get("shrinkage") or {}).get("r_tau2_over_sigma2")
    if configured is not None:
        source, value = "config/v4/calibration.yaml", configured
    else:
        pointer = serving.get("shrinkage_r_file") or getattr(manifest, "shrinkage_r_file", None)
        if not pointer:
            return 0.0, None
        path = Path(pointer)
        path = path if path.is_absolute() else project_root() / path
        source, value = str(pointer), json.loads(path.read_text(encoding="utf-8"))["r"]
    r = float(value)
    if not 0.0 <= r < float("inf"):
        raise ValueError(f"shrinkage r from {source} is not a finite number >= 0: {value!r}")
    return r, source


def typed_warnings(serving: dict, *, exceedance: dict[str, float] | None, low: float, high: float,
                   calibration_path: str | None, created_at: str, now: datetime, gate_passed: bool | None,
                   unit_n: int | None = None, offsets_enabled: bool | None = None) -> list[str]:
    """The V4 warning codes, each firing exactly at its configured threshold (``config/v4/serving.yaml``).

    ``unit_n`` is the number of outcomes seen for the request's unit (None when not tracked); a unit with none is a cold
    start. ``offsets_enabled`` False means no frozen r exists (None: not stated, no code)."""
    codes: list[str] = []
    if exceedance is None:
        codes.append(WARN_EXCEEDANCE_UNAVAILABLE)
    else:
        key = threshold_key(float(serving["long_wait_threshold_minutes"]))
        if key in exceedance and exceedance[key] >= float(serving["long_wait_probability_threshold"]):
            codes.append(WARN_LONG_WAIT)
    if range_is_wide(low, high, float(serving["wide_range_ratio"])):
        codes.append(WARN_WIDE_RANGE)
    if model_is_stale(created_at, now, float(serving["max_model_age_days"])):
        codes.append(WARN_STALE)
    if calibration_path == "pooled" or unit_n == 0:  # pooled margin used (group too small), or a unit with no outcomes yet
        codes.append(WARN_COLD_START)
    if offsets_enabled is False:
        codes.append(WARN_OFFSETS_DISABLED)
    if gate_passed is False:
        codes.append(WARN_UNVALIDATED)
    return codes


class SwapLock:
    """Readers-writer lock for the model state. A request (``predict``, ``feedback``) holds the shared side for its whole
    duration; ``reload_if_pointer_changed`` takes the exclusive side only for the moment it publishes the new state. So a
    request sees ONE model, calibration state and challenger from start to end, never a mixture of old and new, and requests
    never wait for each other. A waiting writer blocks new readers (no starvation). Not re-entrant: do not nest ``read``."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writing = False
        self._writers_waiting = 0

    @contextmanager
    def read(self) -> Iterator[None]:
        with self._cond:
            while self._writing or self._writers_waiting:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if not self._readers:
                    self._cond.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        with self._cond:
            self._writers_waiting += 1
            while self._writing or self._readers:
                self._cond.wait()
            self._writers_waiting -= 1
            self._writing = True
        try:
            yield
        finally:
            with self._cond:
                self._writing = False
                self._cond.notify_all()


def canary_assignment(request_id: str, percent: float) -> bool:
    """True when this request goes to the challenger: ``int(sha256(request_id)[:8], 16) % 100 < percent``. Deterministic (the
    same id always gets the same arm, on every replica); ``percent`` 0 never, 100 always."""
    return int(hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:8], 16) % 100 < percent


class FeedbackError(Exception):
    """Raised for feedback that cannot be used; ``code`` is the HTTP status to return."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


@dataclass
class LoadedModel:
    model: object
    manifest: Manifest
    status: str                  # "ready" or "degraded"
    error: str | None = None


class ServingPipeline:
    def __init__(self, cfg: dict, store: Store | None, model_dir: Path, shadow_dir: Path | None = None,
                 outbox: Outbox | None = None, challenger_dir: Path | None = None, challenger_mode: str = MODE_CANARY,
                 canary_percent: float | None = None, active_pointer: Path | None = None):
        """``store`` may be None: predictions are still served (the database only holds the log and the online
        corrections). ``outbox`` receives the log records that could not be stored.

        V4 only: ``challenger_dir`` is a second model directory. In ``canary`` mode a fraction ``canary_percent`` of
        requests (default: the config canary_percent, 0 = none) is served by it, chosen by a hash of the request id; in
        ``shadow`` mode it is computed and logged for every request but the champion is always served. ``active_pointer`` is
        the atomic pointer file (``opd.registry.rollback``); ``reload_if_pointer_changed`` follows it."""
        self.cfg = cfg
        self.serving = cfg["serving"]
        self.store = store
        self.db_ok = store is not None          # last known state; the supervisor refreshes it with a ping
        self.outbox = outbox
        self.model_dir = Path(model_dir)
        self.shadow_dir = Path(shadow_dir) if shadow_dir else None
        self.cleaner = build_cleaning_pipeline(cfg, batch=False)
        self.v4 = is_v4(cfg)                    # V4 profile: stricter feedback checks, site in the log (V3 unchanged)
        self.timezone = self.serving.get("clinic_timezone", DEFAULT_CLINIC_TIMEZONE)
        self.clock: Callable[[], datetime] = lambda: datetime.now(UTC)    # replaceable in tests
        self.loaded: LoadedModel | None = None
        self.shadow: tuple[object, Manifest] | None = None
        self.exceedance: object | None = None          # V4 only: the P(wait > t) model, None when the directory has none
        self._calibration_scores: list[float] = []
        self._state: tuple[float, dict[str, float], float] | None = None   # time, bias map, q_hat
        # V4 only (empty and unused in V3): per-group log-scale calibration, seeded from the manifest's calibration sets
        self.v4_cfg = v4_calibration_config() if self.v4 else {}
        self._seeds: dict[bool, tuple[list[float], dict[str, list[float]] | None] | None] = {}   # fallback? -> seed
        self._v4_cache: dict[str, tuple] = {}
        self.shrinkage_r = 0.0                  # V4 only: frozen tau^2/sigma^2; 0 = offsets disabled (S4)
        self.shrinkage_source: str | None = None
        self.hier = dict(_HIER_OFF)             # V4 only: hierarchy (Amendment V4-3) constants; "enabled" False = behaviour as before
        # V4 canary / shadow (all inert unless a challenger directory is given AND canary_percent > 0 or mode is shadow)
        self.challenger_dir = Path(challenger_dir) if challenger_dir else None
        self.challenger_mode = challenger_mode
        percent = self.serving.get("canary_percent", 0) if canary_percent is None else canary_percent
        self.canary_percent = float(percent or 0)
        self.challenger: ServingPipeline | None = None
        self.canary_enabled = True              # the pointer file can switch the canary off (after a rollback)
        self.active_pointer = Path(active_pointer) if active_pointer else None
        self._rejected_target: Path | None = None
        self._swap = SwapLock()                 # requests share it; the pointer reload takes it exclusively to publish

    # -- loading ----------------------------------------------------------------------------
    def load(self) -> None:
        try:
            primary, manifest = manifest_io.load_model_dir(self.model_dir)
            try:
                fallback = manifest_io.load_fallback(self.model_dir)
                model: object = GuardedModel(primary, fallback)
            except Exception as error:  # noqa: BLE001
                log.warning("fallback model unavailable: %s", error)
                model = primary
            self.loaded = LoadedModel(model, manifest, "ready")
        except Exception as error:  # noqa: BLE001 - try the fallback before giving up
            log.error("main model failed to load: %s", error)
            try:
                manifest = manifest_io.read_manifest(self.model_dir)
                fallback = manifest_io.load_fallback(self.model_dir)
                self.loaded = LoadedModel(fallback, manifest, "degraded", str(error))
            except Exception as fallback_error:  # noqa: BLE001
                log.error("fallback model failed to load too: %s", fallback_error)
                self.loaded = None
                return
        self._load_calibration(self.loaded.manifest)
        self._load_seeds(self.loaded.manifest)
        self._load_shrinkage()
        self._load_hierarchy()
        self._load_exceedance()
        self._load_shadow()
        self._load_challenger()

    def _load_challenger(self) -> None:
        """V4 only. The challenger is a full second pipeline on the same store: its own manifest, seeds, shrinkage and, above
        all, its own version, under which every score, ACI level and unit offset is keyed. A challenger that fails to load
        in full, or that shares the champion version string (its state would then be the champion state), is not used."""
        self.challenger = None
        wanted = self.v4 and self.challenger_dir is not None and (
            self.challenger_mode == MODE_SHADOW or (self.challenger_mode == MODE_CANARY and self.canary_percent > 0))
        if not wanted:
            return
        child = ServingPipeline(self.cfg, self.store, self.challenger_dir)
        child.load()
        if child.loaded is None or child.loaded.status != "ready":
            log.warning("challenger %s did not load in full; canary/shadow is off", self.challenger_dir)
        elif child.loaded.manifest.version == self.loaded.manifest.version:
            log.warning("challenger has the champion version %r (its state would be shared); canary/shadow is off",
                        child.loaded.manifest.version)
        else:
            self.challenger = child

    def _synced_challenger(self) -> ServingPipeline | None:
        """The challenger, sharing this pipeline store, database status and clock (None when there is none)."""
        child = self.challenger
        if child is not None:
            child.store, child.db_ok, child.clock, child.timezone = self.store, self.db_ok, self.clock, self.timezone
        return child

    def _arm(self, request_id: str) -> str | None:
        """None when canary/shadow is off (nothing extra is logged, behaviour is exactly the single-model one)."""
        if self.challenger is None or not self.canary_enabled:
            return None
        if self.challenger_mode == MODE_SHADOW:
            return ARM_CHAMPION
        return ARM_CHALLENGER if canary_assignment(request_id, self.canary_percent) else ARM_CHAMPION

    _SWAPPED = ("model_dir", "loaded", "shadow", "exceedance", "_calibration_scores", "_state", "_seeds", "_v4_cache",
                "shrinkage_r", "shrinkage_source", "hier", "challenger")

    def reload_if_pointer_changed(self) -> bool:
        """Follow the active-model pointer. Returns True when a different model directory was loaded and put in service.

        A new directory is loaded into a separate pipeline first; if it does not load in full (a degraded start counts as
        failure) the running model is kept and the bad target is not retried until the pointer changes again."""
        if self.active_pointer is None or not self.active_pointer.is_file():
            return False
        try:
            pointer = rollback_io.read_pointer(self.active_pointer)
        except rollback_io.RollbackError as error:
            log.error("active pointer ignored: %s", error)
            return False
        self.canary_enabled = pointer.canary_enabled
        target = rollback_io._absolute(pointer.active)
        if target == self.model_dir or target == self._rejected_target:
            return False
        candidate = ServingPipeline(self.cfg, self.store, target, self.shadow_dir, self.outbox, self.challenger_dir,
                                    self.challenger_mode, self.canary_percent)
        candidate.load()
        if candidate.loaded is None or candidate.loaded.status != "ready":
            log.error("pointer names %s but it does not load in full; keeping %s", target, self.model_dir)
            self._rejected_target = target
            return False
        with self._swap.write():                # in-flight requests finish on the old state; new ones start on the new one
            for name in self._SWAPPED:
                setattr(self, name, getattr(candidate, name))
        self._rejected_target = None
        log.info("model reloaded from the active pointer: %s (version %s)", target, self.loaded.manifest.version)
        return True

    def _load_calibration(self, manifest: Manifest) -> None:
        self._calibration_scores = []
        if manifest.calibration and (self.model_dir / manifest.calibration).is_file():
            held = pd.read_csv(self.model_dir / manifest.calibration)
            self._calibration_scores = list(conformity_scores(held["p10"], held["p90"], held["actual"]))

    def _load_shrinkage(self) -> None:
        """V4 only. No frozen r (the current champion has none) means offsets are disabled and every offset is 0."""
        self.shrinkage_r, self.shrinkage_source = 0.0, None
        if not self.v4:
            return
        try:
            self.shrinkage_r, self.shrinkage_source = resolve_shrinkage_r(self.v4_cfg, self.serving, self.loaded.manifest)
        except Exception as error:  # noqa: BLE001 - an unreadable r must not stop serving; offsets stay off
            log.warning("shrinkage r not loaded (%s); unit offsets are disabled", error)

    def _load_hierarchy(self) -> None:
        """V4 only. ``hierarchy.enabled`` in ``config/v4/calibration.yaml`` (missing block = off) switches on the hierarchical
        offset and margin. The per-level r and the clinic sigma come from the frozen JSON at ``hierarchy.r_file`` (relative
        to the project root, or absolute). Any problem (file missing or broken, bad value) leaves the hierarchy OFF with a
        warning: serving then behaves exactly as without the flag."""
        self.hier = dict(_HIER_OFF)
        if not self.v4:
            return
        cfg = self.v4_cfg.get("hierarchy") or {}
        if not cfg.get("enabled"):
            return
        try:
            path = Path(cfg["r_file"])
            path = path if path.is_absolute() else project_root() / path
            frozen = json.loads(path.read_text(encoding="utf-8"))
            hier = {"enabled": True, "r": float(frozen["r"]), "sigma": float(frozen["sigma"]),
                    "kappa_s": float(cfg["kappa_s"]), "c": float(cfg["clip_c"])}
            for name in ("r", "sigma", "kappa_s", "c"):
                if not 0.0 < hier[name] < float("inf"):
                    raise ValueError(f"hierarchy {name} must be a finite number > 0, got {hier[name]!r}")
            self.hier = hier
        except Exception as error:  # noqa: BLE001 - an unreadable r must not stop serving; the hierarchy stays off
            log.warning("hierarchy not loaded (%s); serving without it", error)
            self.hier = dict(_HIER_OFF)

    def _load_exceedance(self) -> None:
        """V4 only. A model directory without an exceedance model (every model before V4) leaves it None: the response then
        says 'exceedance_unavailable' and never invents a probability."""
        self.exceedance = None
        if not self.v4:
            return
        try:
            self.exceedance = manifest_io.load_exceedance(self.model_dir)
        except Exception as error:  # noqa: BLE001 - a broken exceedance file must not stop point and range serving
            log.warning("exceedance model not loaded: %s", error)

    def _load_seeds(self, manifest: Manifest) -> None:
        """V4: log-scale seed scores from the hybrid's calibration set and, separately, from the fallback GLM's own
        (``manifest.fallback_calibration``). Rows are mapped to ``department|wing`` when the file has both columns;
        otherwise the seed feeds the pooled level only."""
        self._seeds = {False: None, True: None}
        self._v4_cache = {}
        if not self.v4:
            return
        log_cqr = LogCQR(self.serving["alpha"], self.serving["conformal_window"], self.v4_cfg["log_transform"]["offset"])
        for fallback, name in ((False, manifest.calibration), (True, manifest.fallback_calibration)):
            if not name or not (self.model_dir / name).is_file():
                continue
            held = pd.read_csv(self.model_dir / name)
            scores = [float(x) for x in log_cqr.scores(held["p10"], held["p90"], held["actual"])]
            groups = None
            if {"department", "wing"} <= set(held.columns):
                keys = [clinic_group(d, w) for d, w in zip(held["department"], held["wing"], strict=True)]
                groups = {k: [] for k in dict.fromkeys(keys)}
                for key, score in zip(keys, scores, strict=True):
                    groups[key].append(score)
            self._seeds[fallback] = (scores, groups)

    def _load_shadow(self) -> None:
        self.shadow = None
        if self.shadow_dir and (self.shadow_dir / manifest_io.MANIFEST_NAME).is_file():
            try:
                self.shadow = manifest_io.load_model_dir(self.shadow_dir)
            except Exception as error:  # noqa: BLE001 - the shadow model must never stop the API
                log.warning("shadow model not loaded: %s", error)

    @property
    def ready(self) -> bool:
        return self.loaded is not None

    @property
    def status(self) -> str:
        return self.loaded.status if self.loaded else "unavailable"

    # -- shared online state ----------------------------------------------------------------
    def _online_state(self, force: bool = False) -> tuple[dict[str, float], float]:
        """Per-wing corrections and the conformal margin, refreshed every few seconds so that all
        replicas converge on the values stored in the database. Raises if the database is unavailable."""
        ttl = self.serving["cache_ttl_seconds"]
        if not force and self._state and time.monotonic() - self._state[0] < ttl:
            return self._state[1], self._state[2]
        if self.store is None or not self.db_ok:
            raise RuntimeError("database unavailable")
        window = self.serving["conformal_window"]
        scores = (self._calibration_scores + self.store.recent_conformal_scores(window))[-window:]
        conformal = ConformalCQR(self.serving["alpha"], window)
        conformal.add_scores(scores)
        if self.serving.get("aci_gamma", 0.0):
            q_hat = conformal.q_hat_at(self.store.alpha_state(self.serving["alpha"]))   # adaptive level, shared in the DB
        else:
            q_hat = conformal.q_hat
        self._state = (time.monotonic(), self.store.bias_map(), q_hat)
        return self._state[1], self._state[2]

    def online_state_or_fallback(self) -> tuple[dict[str, float], float, bool]:
        """``(bias_map, q_hat, available)``. When the database cannot be read, use the last good state, or the
        calibration set alone with no per-wing correction, and say so (``available`` False)."""
        try:
            bias_map, q_hat = self._online_state()
            return bias_map, q_hat, True
        except Exception as error:  # noqa: BLE001 - any database trouble degrades, never fails, a prediction
            if not isinstance(error, RuntimeError):
                self.db_ok = False
                log.warning("online state unavailable (%s); serving without live corrections", error)
            if self._state is not None:
                return self._state[1], self._state[2], False
            conformal = ConformalCQR(self.serving["alpha"], self.serving["conformal_window"])
            conformal.add_scores(self._calibration_scores)
            return {}, conformal.q_hat, False

    # -- V4 calibration state (version- and group-keyed) ---------------------------------------------------
    def _state_version(self, fallback: bool) -> str:
        """The key under which a model's V4 scores and ACI state live. The manifest version for the main model, a
        separate key for the fallback GLM (its own scores and ACI state, never the hybrid's). NOTE: it is only as
        unique as ``manifest.version``; two trainings that reuse one version string would share state."""
        version = self.loaded.manifest.version
        return f"{version[:28]}:fb" if fallback else version

    def _new_calibrator(self) -> MondrianCQR:
        return MondrianCQR(self.serving["alpha"], self.serving["conformal_window"],
                           self.v4_cfg["log_transform"]["offset"], self.v4_cfg["mondrian"]["min_group_n"])

    def _seeded_calibrator(self, fallback: bool) -> MondrianCQR:
        calibrator = self._new_calibrator()
        seed = self._seeds.get(fallback)
        if seed is not None:
            scores, groups = seed
            calibrator.pooled.add_scores(scores)
            for key, values in (groups or {}).items():
                if self.hier["enabled"]:            # a seed row has department and wing: in-support, so it feeds every level
                    for level in scale_chain_of(f"{SUPPORT_IN}|{key}")[:-1]:
                        calibrator._group(level).add_scores(values)
                else:
                    calibrator._group(key).add_scores(values)
        return calibrator

    def _online_state_v4(self, fallback: bool, force: bool = False) -> tuple:
        """``(bias_map, calibrator, alpha_groups, alpha_pooled, wing_state)`` for the current model version, refreshed like
        the V3 state. The calibrator holds the seed (manifest calibration set) plus this version's stored scores.
        ``wing_state`` is ``{wing: (stored correction, n)}`` (read with ``bias_map``, for the V4 shrinkage).
        Raises if the database is unavailable."""
        version = self._state_version(fallback)
        ttl = self.serving["cache_ttl_seconds"]
        cached = self._v4_cache.get(version)
        if not force and cached and time.monotonic() - cached[0] < ttl:
            return cached[1:]
        if self.store is None or not self.db_ok:
            raise RuntimeError("database unavailable")
        window, alpha = self.serving["conformal_window"], self.serving["alpha"]
        calibrator = self._seeded_calibrator(fallback)
        groups = self.store.v4_groups(version)
        if self.hier["enabled"]:
            # each stored row (finest scale key) feeds every level of its chain, in time order; the windows keep the newest
            for grp, score in self.store.v4_score_rows(version, 3 * window):
                calibrator.add_score_chain(scale_chain_of(_support_key(grp)), score)
        else:
            calibrator.pooled.add_scores(self.store.v4_scores(version, None, window))   # the window keeps the newest
            for key in groups:
                calibrator._group(key).add_scores(self.store.v4_scores(version, key, window))
        levels = self.store.v4_alpha_state(version, [*groups, POOLED_GROUP], alpha)
        alpha_pooled = levels.pop(POOLED_GROUP)
        state = (time.monotonic(), self.store.bias_map(), calibrator, levels, alpha_pooled, self.store.bias_state())
        self._v4_cache[version] = state
        return state[1:]

    def online_state_v4_or_fallback(self, fallback: bool) -> tuple[dict, MondrianCQR, dict, float | None, bool]:
        """``(bias_map, calibrator, alpha_groups, alpha_pooled, available)``; see ``_state_v4_full`` (this drops ``wing_state``)."""
        bias_map, calibrator, alpha_groups, alpha_pooled, _, available = self._state_v4_full(fallback)
        return bias_map, calibrator, alpha_groups, alpha_pooled, available

    def _state_v4_full(self, fallback: bool) -> tuple[dict, MondrianCQR, dict, float | None, dict, bool]:
        """``(bias_map, calibrator, alpha_groups, alpha_pooled, wing_state, available)``. When the database cannot be read:
        the last good state, else the manifest seed alone with no per-wing correction and no ACI level (fixed alpha)."""
        try:
            return (*self._online_state_v4(fallback), True)
        except Exception as error:  # noqa: BLE001 - database trouble degrades, never fails, a prediction
            if not isinstance(error, RuntimeError):
                self.db_ok = False
                log.warning("V4 online state unavailable (%s); serving without live corrections", error)
            cached = self._v4_cache.get(self._state_version(fallback))
            if cached is not None:
                return (*cached[1:], False)
            return {}, self._seeded_calibrator(fallback), {}, None, {}, False

    def database_status(self) -> str:
        return "ok" if self.store is not None and self.db_ok else "unavailable"

    def attach_store(self, store: Store) -> None:
        """A database that was unreachable at start (or went away) is back: use it and replay the outbox."""
        self.store = store
        self.db_ok = True
        self._state = None
        self._v4_cache = {}
        self.replay_outbox()

    def replay_outbox(self) -> int:
        if self.outbox is None or self.store is None or not self.outbox.pending():
            return 0
        sent = self.outbox.replay(lambda record: self.store.log_prediction(record, ignore_duplicates=True))
        if sent:
            log.info("replayed %d logged predictions from the outbox", sent)
        return sent

    def _log_prediction(self, record: dict) -> None:
        """Store the record; if the database is down (or the write fails) keep it in the outbox instead."""
        if self.store is not None and self.db_ok:
            try:
                self.store.log_prediction(record)
                return
            except Exception:  # noqa: BLE001 - serving beats logging
                self.db_ok = False
                log.exception("could not log prediction %s; keeping it in the outbox", record["request_id"])
        if self.outbox is not None:
            self.outbox.append(record)
        else:
            log.error("prediction %s was served but could not be logged (no outbox configured)", record["request_id"])

    # -- prediction -------------------------------------------------------------------------
    def _frame(self, request: dict) -> pd.DataFrame:
        row = {name: request[name] for name in RAW_FEATURES}
        visit = request.get("visit_date")
        row["date"] = pd.Timestamp(visit) if visit else today_local(self.timezone)
        return self.cleaner.transform(pd.DataFrame([row]))

    def _logged_inputs(self, request: dict) -> dict:
        """What goes in the log's free-text ``inputs`` field. ``site`` is kept in V4 (or when it is not the default),
        so the V3 log content is unchanged for V3 requests."""
        inputs = _jsonable(request)
        if "site" in inputs and not self.v4 and inputs["site"] == self.serving.get("default_site", "default"):
            del inputs["site"]
        return inputs

    def _out_of_range(self, request: dict) -> list[str]:
        """Names of the numeric inputs outside the training range (the one check behind the warnings and the V4 support stratum)."""
        ranges = self.loaded.manifest.feature_ranges
        return [name for name in NUMERIC_FEATURES
                if name in ranges and name in request and (request[name] < ranges[name][0] or request[name] > ranges[name][1])]

    def _warnings(self, request: dict) -> list[str]:
        ranges = self.loaded.manifest.feature_ranges
        notes = []
        for name in self._out_of_range(request):
            low, high = ranges[name]
            notes.append(f"{name} = {request[name]:g} is outside the range seen in training "
                         f"({low:g} to {high:g}); the estimate extends the learned trend, "
                         f"so treat it with extra caution")
        return notes

    def predict(self, request: dict, request_id: str, defer: list | None = None) -> dict:
        """``defer`` collects work that can run after the response is sent (the silent shadow model).

        V4 canary: the arm (champion or challenger) is chosen from the request id; the arm's own pipeline computes the answer
        and it is logged here, with the model version and arm, under the request id. Shadow mode serves the champion and
        computes the challenger afterwards."""
        if not self.ready:
            raise RuntimeError("model not loaded")
        with self._swap.read():                 # one model state for the whole computation and its log record
            arm = self._arm(request_id)
            server = self._synced_challenger() if arm == ARM_CHALLENGER else self
            result, record, features = server._compute(request, request_id, arm)
            self._log_prediction(record)
            shadow_mode = self.challenger_mode == MODE_SHADOW
        if defer is not None:
            defer.append(lambda: self._run_shadow(request_id, features))
        else:
            self._run_shadow(request_id, features)
        if arm is not None and shadow_mode:
            if defer is not None:
                defer.append(lambda: self._run_challenger_shadow(request, request_id))
            else:
                self._run_challenger_shadow(request, request_id)
        return result

    def _run_challenger_shadow(self, request: dict, request_id: str) -> None:
        """V4 shadow mode: the challenger answers the same request; its shown range and median are logged, never returned."""
        with self._swap.read():
            child = self._synced_challenger()
            if child is None or self.store is None or not self.db_ok:
                return
            try:
                _, record, _ = child._compute(request, request_id, ARM_CHALLENGER)
                self.store.log_challenger_v4(request_id, record["model_version"], record["model_kind"], record["p10"],
                                             record["p50"], record["p90"], record["estimate"])
            except Exception:  # noqa: BLE001 - the challenger must never disturb the champion
                log.exception("challenger shadow prediction failed for %s", request_id)

    def _compute(self, request: dict, request_id: str, arm: str | None = None) -> tuple[dict, dict, pd.DataFrame]:
        """``(response, log record, features)`` of this pipeline model. Nothing is written. ``arm`` (V4 canary/shadow only)
        adds the model version and arm to the logged ``v4_output``; None leaves the log exactly as before."""
        frame = self._frame(request)
        features = build_features(
            frame, baseline_kind=self.cfg["baseline"]["kind"],
            default_consult_min=self.cfg["features"]["default_avg_consult_min"], timezone=self.timezone)
        model = self.loaded.model
        if isinstance(model, GuardedModel):
            raw, kind = model.predict_with_kind(features)
        else:
            raw, kind = model.predict_quantiles(features), getattr(model, "kind", "model")
        p10, p50, p90 = (float(raw[c].iloc[0]) for c in ("p10", "p50", "p90"))

        wing = request["wing"]
        calibration_path = None
        offset_info = None
        if self.v4:
            bias, low, mid, high, estimate, state_available, calibration_path, offset_info = self._range_v4(
                request, kind, p10, p50, p90)
        else:
            bias_map, q_hat, state_available = self.online_state_or_fallback()
            bias = bias_map.get(wing, 0.0)
            low, mid, high, estimate = (float(v) for v in combine(
                p10, p50, p90, bias=bias, q_hat=q_hat, blend=self.serving["headline_blend"]))

        drivers, reference = self._drivers(model, kind, frame, features, p50, bias, mid, estimate,
                                           offset_minutes=offset_info["minutes"] if offset_info else 0.0)
        v4_output = self._v4_output(features, low, high, calibration_path, offset_info) if self.v4 else None
        inputs = self._logged_inputs(request)
        if v4_output is not None:                              # same JSON field as the site; no new database column
            inputs["v4_output"] = {"exceedance": v4_output["exceedance"], "exceedance_raw": v4_output["exceedance_raw"],
                                   "warnings": v4_output["warnings"], "offset": v4_output["offset"],
                                   "wing_bias": v4_output["wing_bias"]}
            if arm is not None:
                inputs["v4_output"].update({"model_version": self.loaded.manifest.version, "arm": arm})
        record = {
            "request_id": request_id, "created_at": _now(), "inputs": inputs,
            "wing": wing, "p10": low, "p50": mid, "p90": high, "estimate": estimate,
            "p10_raw": p10, "p50_raw": p50, "p90_raw": p90, "bias_minutes": bias,
            "model_version": self.loaded.manifest.version, "model_kind": kind,
        }

        notes = self._warnings(request) + ([] if state_available else [DEGRADED_WARNING])
        extra = {}
        if calibration_path is not None:                       # V4 only; the V3 response is unchanged
            if calibration_path == PATH_FALLBACK_UNCALIBRATED:
                notes.append(FALLBACK_UNCALIBRATED_WARNING)
            notes.append(f"calibration_path:{calibration_path}")
            extra = {"calibration_path": calibration_path}
        if v4_output is not None:
            notes.extend(v4_output["warnings"])
            extra = {**extra, "exceedance": v4_output["exceedance"], "disclaimer": PATIENT_DISCLAIMER}
        response = {
            **extra,
            "request_id": request_id,
            "estimate": round(estimate, 1),
            "range": {"low": round(low, 1), "high": round(high, 1), "confidence": 1 - self.serving["alpha"]},
            "median": round(mid, 1),
            "baseline_minutes": round(reference, 1) if reference is not None else None,
            "drivers": drivers,
            "model_version": self.loaded.manifest.version,
            "model_kind": kind,
            "status": self.loaded.status,
            "warnings": notes,
        }
        return response, record, features

    def _v4_output(self, features: pd.DataFrame, low: float, high: float, calibration_path: str | None,
                   offset_info: dict) -> dict:
        """V4 only: P(wait > t) clamped to the shown range (None when the directory has no exceedance model, or it fails),
        and the typed warning codes."""
        exceedance = exceedance_raw = unrounded = None
        if self.exceedance is not None:
            try:
                result = self.exceedance.predict_from_features(features, low, high)
                unrounded = {k: float(result.clamped[k].iloc[0]) for k in result.clamped.columns}
                exceedance = {k: round(v, 4) for k, v in unrounded.items()}
                exceedance_raw = {k: round(float(result.raw[k].iloc[0]), 4) for k in result.raw.columns}
            except Exception:  # noqa: BLE001 - never fabricate and never fail the prediction
                log.exception("exceedance prediction failed; serving without it")
                exceedance = exceedance_raw = unrounded = None
        manifest = self.loaded.manifest
        codes = typed_warnings(self.serving, exceedance=unrounded, low=low, high=high,
                               calibration_path=calibration_path, created_at=manifest.created_at, now=self.clock(),
                               gate_passed=manifest.gate_passed,
                               unit_n=offset_info["n"] if offset_info["enabled"] else None,
                               offsets_enabled=offset_info["enabled"])
        # what the feedback needs to recompute the SAME score: the offset used at prediction time (no new database column)
        logged_offset = {k: offset_info[k] for k in ("unit", "enabled", "r", "n", "k", "log_offset")}
        if "hier" in offset_info:                    # hierarchy: what the feedback needs to split the residual per level
            logged_offset["hier"] = offset_info["hier"]
        wing = offset_info.get("wing_bias")
        logged_wing = {k: (round(float(wing[k]), 6) if k in ("stored_minutes", "weight", "applied_minutes") else wing[k])
                       for k in ("stored_minutes", "n", "weight", "applied_minutes", "n0")} if wing else None
        return {"exceedance": exceedance, "exceedance_raw": exceedance_raw, "warnings": codes, "offset": logged_offset,
                "wing_bias": logged_wing}

    def _is_fallback(self, kind: str) -> bool:
        return self.loaded.status == "degraded" or kind == FALLBACK_KIND

    def _unit_offset(self, request: dict, fallback: bool, applies: bool) -> dict:
        """The unit's shrunk log offset k_u m_u (S4), read from the (model version, unit) state.

        ``enabled`` is False when no frozen r exists (offset 0 everywhere, 'offsets_disabled'). A unit with no outcomes yet
        has n = 0 and offset exactly 0. ``n`` is None when the state could not be read (database down): offset 0 then.
        """
        unit = clinic_unit(request.get("site"), request["wing"], request["department"],
                           self.serving.get("default_site", "default"))
        info = {"unit": unit, "enabled": self.shrinkage_r > 0.0, "r": self.shrinkage_r, "n": None, "k": 0.0,
                "log_offset": 0.0, "minutes": 0.0}
        if not info["enabled"] or not applies:
            return info
        if self.store is None or not self.db_ok:
            return info
        try:
            ewma, n = self.store.v4_offset_state(self._state_version(fallback), [unit]).get(unit, (0.0, 0))
        except Exception as error:  # noqa: BLE001 - database trouble degrades, never fails, a prediction
            self.db_ok = False
            log.warning("unit offset unavailable (%s); serving without it", error)
            return info
        info.update(n=int(n), k=shrinkage_factor(n, self.shrinkage_r), log_offset=unit_offset(ewma, n, self.shrinkage_r))
        return info

    def _range_v4(self, request: dict, kind: str, p10: float, p50: float, p90: float):
        """V4 range: unit offset on the log scale, THEN the multiplicative group-conditional margin on log(y + 1), THEN the
        bounded ACI level of the group.

        Returns ``(bias, low, mid, high, estimate, state_available, path, offset_info)``. ``path`` is 'group', 'pooled',
        'fallback' (the fallback GLM with its own calibration) or 'fallback_uncalibrated' (the GLM's own raw range: the
        hybrid's margin is never applied to it, and no offset either).
        """
        if self.hier["enabled"]:
            return self._range_v4_hier(request, kind, p10, p50, p90)
        fallback = self._is_fallback(kind)
        group = clinic_group(request["department"], request["wing"])
        bias_map, calibrator, alpha_groups, alpha_pooled, wing_state, available = self._state_v4_full(fallback)
        stored, wing_n = wing_state.get(request["wing"], (bias_map.get(request["wing"], 0.0), 0))
        weight = wing_bias_weight(wing_n)
        bias = stored * weight                  # V4 only: the applied correction is shrunk by the outcomes seen (see the constant)
        shifted = [max(v + bias, 0.0) for v in (p10, p50, p90)]
        uncalibrated = fallback and self._seeds.get(True) is None
        offset_info = self._unit_offset(request, fallback, applies=not uncalibrated)
        offset_info["wing_bias"] = {"stored_minutes": stored, "n": int(wing_n), "weight": weight, "applied_minutes": bias,
                                    "n0": WING_BIAS_SHRINK_N0}
        if offset_info["log_offset"] != 0.0:                 # all three quantiles together, before the margin
            moved = [float(v) for v in apply_offset_minutes(shifted, offset_info["log_offset"])]
            offset_info["minutes"] = moved[1] - shifted[1]
            shifted = moved
        if uncalibrated:
            low, high = shifted[0], max(shifted[2], shifted[0])        # the GLM's own training-spread range
            path = PATH_FALLBACK_UNCALIBRATED
        else:
            lows, highs, paths = calibrator.interval(shifted[0], shifted[2], group, alpha_groups=alpha_groups,
                                                     alpha_pooled=alpha_pooled)
            low, high, path = float(lows[0]), float(highs[0]), (PATH_FALLBACK if fallback else paths[0])
        mid = min(max(shifted[1], low), high)
        estimate = min(mid + self.serving["headline_blend"] * (high - mid), high)
        return bias, low, mid, high, estimate, available, path, offset_info

    def _hier_offset(self, keys: list[str], fallback: bool, applies: bool, out_of_support: bool,
                     scale_keys: list[str]) -> dict:
        """Hierarchy: the location offset sum_l k_l m_l over the keys (coarse to fine), read from the (model version, key) states.

        Same shape and database-down handling as ``_unit_offset`` (offset 0 and ``n`` None when the state cannot be read);
        ``unit`` is the finest key, ``n`` and ``k`` those of the finest level, ``log_offset`` the TOTAL offset."""
        r = self.hier["r"]
        info = {"unit": keys[-1], "enabled": True, "r": r, "n": None, "k": 0.0, "log_offset": 0.0, "minutes": 0.0,
                "hier": {"location_keys": list(keys), "per_level_offsets": [0.0] * len(keys),
                         "per_level_n": [0] * len(keys), "scale_keys": list(scale_keys),
                         "out_of_support": out_of_support}}
        if not applies or self.store is None or not self.db_ok:
            return info
        try:
            states = self.store.v4_offset_state(self._state_version(fallback), keys)
        except Exception as error:  # noqa: BLE001 - database trouble degrades, never fails, a prediction
            self.db_ok = False
            log.warning("hierarchy offset unavailable (%s); serving without it", error)
            return info
        total, per_level = hierarchical_offset(states, keys, [1.0 / r] * len(keys))
        ns = [int(states.get(key, (0.0, 0))[1]) for key in keys]
        info.update(n=ns[-1], k=shrinkage_factor(ns[-1], r), log_offset=total)
        info["hier"].update(per_level_offsets=per_level, per_level_n=ns)
        return info

    def _range_v4_hier(self, request: dict, kind: str, p10: float, p50: float, p90: float):
        """Hierarchy (Amendment V4-3) version of ``_range_v4``, same return value. No V3-style wing bias is applied; the offset
        is the sum over the wing, wing|department and unit levels (each shrunk, an unseen level adds exactly 0), applied to all
        three quantiles; the margin blends the finest scale group with its parents (support stratum in the key) at the ACI
        level of the FINEST group."""
        fallback = self._is_fallback(kind)
        _, calibrator, alpha_groups, _, _, available = self._state_v4_full(fallback)
        out_of_support = bool(self._out_of_range(request))
        keys = level_keys(request.get("site"), request["wing"], request["department"], out_of_support,
                          self.serving.get("default_site", "default"))
        uncalibrated = fallback and self._seeds.get(True) is None
        offset_info = self._hier_offset(keys["location"], fallback, not uncalibrated, out_of_support, keys["scale"])
        offset_info["wing_bias"] = {"stored_minutes": 0.0, "n": 0, "weight": 0.0, "applied_minutes": 0.0,
                                    "n0": WING_BIAS_SHRINK_N0}
        shifted = [max(v, 0.0) for v in (p10, p50, p90)]
        if offset_info["log_offset"] != 0.0:
            moved = [float(v) for v in apply_offset_minutes(shifted, offset_info["log_offset"])]
            offset_info["minutes"] = moved[1] - shifted[1]
            shifted = moved
        if uncalibrated:
            low, high = shifted[0], max(shifted[2], shifted[0])
            path = PATH_FALLBACK_UNCALIBRATED
        else:
            q, label = calibrator.margin_chain(keys["scale"], alpha_groups.get(keys["scale"][0]), self.hier["kappa_s"],
                                               q_max=self.hier["c"] * self.hier["sigma"])   # F8: bounded influence on the scale
            lows, highs = calibrator.pooled.interval_at_margin(shifted[0], shifted[2], q)
            low, high, path = float(lows), float(highs), (PATH_FALLBACK if fallback else label)
        mid = min(max(shifted[1], low), high)
        estimate = min(mid + self.serving["headline_blend"] * (high - mid), high)
        return 0.0, low, mid, high, estimate, available, path, offset_info

    def _drivers(self, model, kind, frame, features, p50_raw, bias, mid, estimate, offset_minutes: float = 0.0):
        """Minutes added or removed by each input group; the list sums to the headline estimate."""
        primary = model.primary if isinstance(model, GuardedModel) else model
        if kind != "hybrid" or not isinstance(primary, HybridModel):
            return [], None
        explanation = explain_median(
            primary, frame.iloc[0], features.iloc[0],
            {"baseline_kind": self.cfg["baseline"]["kind"],
             "default_consult_min": self.cfg["features"]["default_avg_consult_min"]})
        drivers = [{"key": g["key"], "factor": g["factor"], "minutes": round(g["minutes"], 2)}
                   for g in explanation["groups"]]
        drivers.sort(key=lambda d: abs(d["minutes"]), reverse=True)
        if abs(bias) >= 0.05:
            drivers.append({"key": "recent_correction", "minutes": round(bias, 2),
                            "factor": "Recent correction from outcomes in this wing"})
        if abs(offset_minutes) >= 0.05:
            drivers.append({"key": "unit_offset", "minutes": round(offset_minutes, 2),
                            "factor": "Recent correction from outcomes in this unit (shrunk towards zero)"})
        limits = (p50_raw - explanation["median_minutes"]) + (mid - (p50_raw + bias + offset_minutes))
        if abs(limits) >= 0.05:
            drivers.append({"key": "limits", "minutes": round(limits, 2),
                            "factor": "Rounding and minimum-wait limits"})
        margin = estimate - mid
        if abs(margin) >= 0.05:
            drivers.append({"key": "safety_margin", "minutes": round(margin, 2),
                            "factor": "Safety margin (leans towards the longer wait)"})
        return drivers, explanation["reference_minutes"]

    def _run_shadow(self, request_id: str, features: pd.DataFrame) -> None:
        shadow = self.shadow                    # read once: a reload may replace it while this runs
        if shadow is None or self.store is None or not self.db_ok:
            return
        try:
            model, manifest = shadow
            out = model.predict_quantiles(features)
            self.store.log_shadow(request_id, manifest.version, getattr(model, "kind", "shadow"),
                                  float(out["p10"].iloc[0]), float(out["p50"].iloc[0]),
                                  float(out["p90"].iloc[0]))
        except Exception:  # noqa: BLE001
            log.exception("shadow prediction failed for %s", request_id)

    # -- feedback ---------------------------------------------------------------------------
    def _check_feedback_v4(self, prediction: dict, actual: float) -> None:
        """V4 only. Reject feedback that cannot be a real outcome, BEFORE anything is written (so a rejection leaves
        the outcome table, the wing correction, the conformal scores and the adaptive state untouched)."""
        low, high = self.serving.get("feedback_wait_range", [0, 1440])
        if not low <= actual <= high:
            raise FeedbackError(f"actual_wait_min must be between {low:g} and {high:g}", 422)
        elapsed = self.clock() - parse_iso(prediction["created_at"])
        if elapsed.total_seconds() < 0:
            raise FeedbackError("The prediction's timestamp is in the future (clock skew); feedback refused", 409)
        max_age_h = float(self.serving.get("max_feedback_age_h", 24))
        if elapsed.total_seconds() > max_age_h * 3600:
            raise FeedbackError(f"Feedback is older than {max_age_h:g} hours after the prediction", 422)
        tolerance = float(self.serving.get("feedback_wait_tolerance_min", 5))
        if actual > elapsed.total_seconds() / 60.0 + tolerance:
            raise FeedbackError("The reported wait is longer than the time since the prediction was made", 422)

    def _v4_feedback(self, prediction: dict, actual: float, applied: float, missed: bool) -> dict | None:
        """What V4 stores with the feedback, in the same transaction: the log-scale score (of the range BEFORE the
        calibration margin, i.e. the model quantiles plus the wing correction that was applied) under the model version
        and group, and the bounded ACI step of the level that produced the shown range.

        The level is the group's when the group had enough scores (path 'group'), else the pooled one; the path is
        re-derived here from the stored counts (it can differ from serving time only if the group crossed
        ``min_group_n`` between the prediction and its feedback).
        """
        fallback = prediction["model_kind"] == FALLBACK_KIND
        if fallback and self._seeds.get(True) is None:
            return None                                          # uncalibrated fallback: nothing to learn from or apply
        inputs = json.loads(prediction["inputs"])
        group = clinic_group(inputs["department"], prediction["wing"])
        version = self._state_version(fallback)
        # the score is on the OFFSET-ADJUSTED quantiles: the offset used at prediction time is read from the log (so the
        # same score is recomputed even if the unit's state moved since), then added to the log of the pre-offset quantiles
        logged = (inputs.get("v4_output") or {}).get("offset") or {}
        log_offset = float(logged.get("log_offset", 0.0))
        pre = [max(prediction[c] + applied, 0.0) for c in ("p10_raw", "p50_raw", "p90_raw")]
        g_low, g_high = (float(v) for v in apply_offset(to_log([pre[0], pre[2]]), log_offset))
        score = float(conformity_scores(g_low, g_high, to_log(actual)))
        hier = logged.get("hier")
        if hier and self.hier["enabled"]:                        # the prediction was made by the hierarchy: learn per level
            return self._v4_feedback_hier(version, hier, pre, actual, score, missed)
        seed = self._seeds.get(fallback)
        seeded = len((seed[1] or {}).get(group, [])) if seed else 0
        group_n = min(self.serving["conformal_window"], seeded + self.store.v4_group_count(version, group))
        level = group if group_n >= self.v4_cfg["mondrian"]["min_group_n"] else POOLED_GROUP
        aci = None
        if float(self.serving.get("aci_gamma", 0.0)):
            bounds = self.v4_cfg["aci"]
            aci = {"group": level, "alpha": self.serving["alpha"], "gamma": float(bounds["gamma"]),
                   "missed": missed, "alpha_t_min": bounds["alpha_t_min"], "alpha_t_max": bounds["alpha_t_max"]}
        offset = None
        if self.shrinkage_r > 0.0 and not hier:                  # the unit's outcome joins its EWMA in the same transaction
            unit = logged.get("unit") or clinic_unit(inputs.get("site"), prediction["wing"], inputs["department"],
                                                     self.serving.get("default_site", "default"))
            offset = {"unit": unit, "residual": float(log_residual(actual, pre[1])),
                      "lam": float(self.serving["bias_lambda"])}
        return {"model_version": version, "group": group, "score": score, "aci": aci, "offset": offset}

    def _v4_feedback_hier(self, version: str, hier: dict, pre: list[float], actual: float, score: float,
                          missed: bool) -> dict:
        """Hierarchy feedback: the score is stored under the FINEST scale key, the ACI step is that key's (never the pooled
        level), and every location level gets its own residual (``split_residual`` with the offsets logged at prediction time),
        folded with the innovation clipped at c * sigma."""
        finest = hier["scale_keys"][0]
        aci = None
        if float(self.serving.get("aci_gamma", 0.0)):
            bounds = self.v4_cfg["aci"]
            aci = {"group": finest, "alpha": self.serving["alpha"], "gamma": float(bounds["gamma"]),
                   "missed": missed, "alpha_t_min": bounds["alpha_t_min"], "alpha_t_max": bounds["alpha_t_max"]}
        residuals = split_residual(float(log_residual(actual, pre[1])), hier["per_level_offsets"])
        bound = self.hier["c"] * self.hier["sigma"]
        kappa = 1.0 / self.hier["r"]
        offsets = [{"unit": key, "residual": float(res), "lam": float(self.serving["bias_lambda"]), "bound": bound,
                    "kappa": kappa}
                   for key, res in zip(hier["location_keys"], residuals, strict=True)]
        # V4-4 C2: B = k(1) c sigma, the most one outcome may move the TOTAL log offset (the store scales every level's update
        # to it). The store writes ``total_offset_move`` back into this dict, and ``_feedback`` reports it.
        move_bound = shrinkage_factor(1, self.hier["r"]) * bound
        return {"model_version": version, "group": finest, "score": score, "aci": aci, "offset": None, "offsets": offsets,
                "move_bound": move_bound}

    def _feedback_server(self, prediction: dict) -> ServingPipeline | None:
        """V4: the pipeline whose version produced this prediction, so a score, ACI step or unit offset is only ever stored
        under the version that made the prediction. None when no loaded model has that version (for example the prediction
        came from a model since swapped out): the outcome is still recorded, but no version-keyed state is touched."""
        version = prediction["model_version"]
        if self.loaded.manifest.version == version:
            return self
        child = self._synced_challenger()
        if child is not None and child.loaded.manifest.version == version:
            return child
        return None

    def feedback(self, request_id: str, actual: float) -> dict:
        with self._swap.read():                 # the whole outcome is folded into ONE model version's state
            return self._feedback(request_id, actual)

    def _feedback(self, request_id: str, actual: float) -> dict:
        if self.store is None or not self.db_ok:
            raise FeedbackError("Database unavailable", 503)
        try:
            prediction = self.store.get_prediction(request_id)
            if prediction is None:
                raise FeedbackError("Unknown request_id", 404)
            if self.v4:
                self._check_feedback_v4(prediction, actual)
            error = actual - prediction["p50_raw"]
            applied = prediction["bias_minutes"]
            score = float(conformity_scores(prediction["p10_raw"] + applied,
                                            prediction["p90_raw"] + applied, actual))
            # one transaction: outcome + wing correction + conformal score, so a failure leaves nothing half-done
            gamma = float(self.serving.get("aci_gamma", 0.0))
            missed = bool(actual < prediction["p10"] or actual > prediction["p90"])      # outside the range that was SHOWN
            v4 = None
            if self.v4:
                server = self._feedback_server(prediction)
                v4 = server._v4_feedback(prediction, actual, applied, missed) if server is not None else None
            bias = self.store.record_feedback(request_id, actual, wing=prediction["wing"], error=error,
                                              lam=self.serving["bias_lambda"], cap=self.serving["bias_cap_minutes"],
                                              score=score,
                                              aci=(self.serving["alpha"], gamma, missed) if gamma and not self.v4
                                              else None,       # V4 never touches the version-less V3 'aci:alpha'
                                              v4=v4)
        except DuplicateOutcome:
            raise FeedbackError("Feedback for this request was already recorded", 409) from None
        except SQLAlchemyError:
            self.db_ok = False
            log.exception("feedback could not be stored")
            raise FeedbackError("Database unavailable", 503) from None
        self._state = None                      # this replica sees the update immediately
        self._v4_cache = {}
        if self.challenger is not None:
            self.challenger._v4_cache = {}
        response = {"request_id": request_id, "recorded": True, "error_minutes": round(error, 2),
                    "wing_correction_minutes": round(bias, 2)}
        if v4 is not None and "total_offset_move" in v4:        # hierarchy only (V4-4 criterion 4a); never present with the flag off
            response["total_offset_move"] = v4["total_offset_move"]
        return response


def _now() -> str:
    from opd.serving.store import now_iso

    return now_iso()


def _jsonable(request: dict) -> dict:
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in request.items()}
