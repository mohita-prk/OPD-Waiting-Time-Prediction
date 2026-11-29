"""Database for the API: prediction log, outcomes, online corrections and calibration scores.

SQLAlchemy Core, so the same code runs on SQLite (local) and Postgres (cloud, shared by every
replica). The per-wing correction is updated inside one transaction with a row lock, so two
replicas receiving feedback at once cannot lose an update.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError

from opd.calibration.conformal import aci_update
from opd.calibration.hierarchy import (
    exact_move_scale,
    hierarchical_offset,
    limit_total_move,
    robust_innovation,
)
from opd.calibration.mondrian import bounded_aci_update
from opd.calibration.online_bias import next_bias
from opd.calibration.shrinkage import ewma_update
from opd.interfaces import (
    OUTCOME_COLUMNS,
    PREDICTION_LOG_COLUMNS,
    TABLE_CONFORMAL_SCORES,
    TABLE_CONFORMAL_SCORES_V4,
    TABLE_ONLINE_STATE,
    TABLE_OUTCOMES,
    TABLE_PREDICTION_LOG,
    TABLE_SHADOW_LOG,
)

metadata = MetaData()

prediction_log = Table(
    TABLE_PREDICTION_LOG, metadata,
    Column("request_id", String(64), primary_key=True),
    Column("created_at", String(32), nullable=False),
    Column("inputs", Text, nullable=False),
    Column("wing", String(32), nullable=False),
    *[Column(name, Float, nullable=False)
      for name in ("p10", "p50", "p90", "estimate", "p10_raw", "p50_raw", "p90_raw", "bias_minutes")],
    Column("model_version", String(32), nullable=False),
    Column("model_kind", String(32), nullable=False),
)
outcomes = Table(
    TABLE_OUTCOMES, metadata,
    Column("request_id", String(64), primary_key=True),
    Column("actual_wait_min", Float, nullable=False),
    Column("created_at", String(32), nullable=False),
)
online_state = Table(
    TABLE_ONLINE_STATE, metadata,
    Column("key", String(64), primary_key=True),
    Column("value", Float, nullable=False),
    Column("n", Integer, nullable=False),
    Column("updated_at", String(32), nullable=False),
)
conformal_scores = Table(
    TABLE_CONFORMAL_SCORES, metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    # unique: one score per answered request. New databases only; there is no migration tool, so an existing
    # database keeps its old schema (a duplicate is then still stopped by the unique outcome row).
    Column("request_id", String(64), nullable=False, unique=True),
    Column("score", Float, nullable=False),
    Column("created_at", String(32), nullable=False),
)
# V4 profile only. A NEW table (there is no migration tool, so existing tables are never altered). Every row belongs
# to one model version and one group, so a model swap starts with no scores by construction (queries filter on the
# version). The score is on the log scale, g(y) = log(y + 1); see opd.calibration.mondrian.
conformal_scores_v4 = Table(
    TABLE_CONFORMAL_SCORES_V4, metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", String(64), nullable=False, unique=True),
    Column("model_version", String(32), nullable=False, index=True),
    Column("grp", String(128), nullable=False),
    Column("score", Float, nullable=False),
    Column("created_at", String(32), nullable=False),
)
# V4 profile only (S6). The challenger's CALIBRATED output for a request the champion served (shadow mode), so the shadow
# report can compare coverage and width as well as the median. A new table: existing tables are never altered.
TABLE_CHALLENGER_LOG_V4 = "challenger_log_v4"
challenger_log_v4 = Table(
    TABLE_CHALLENGER_LOG_V4, metadata,
    Column("request_id", String(64), primary_key=True),
    Column("model_version", String(32), nullable=False),
    Column("model_kind", String(32), nullable=False),
    *[Column(name, Float, nullable=False) for name in ("p10", "p50", "p90", "estimate")],
    Column("created_at", String(32), nullable=False),
)
shadow_log = Table(
    TABLE_SHADOW_LOG, metadata,
    Column("request_id", String(64), primary_key=True),
    Column("model_version", String(32), nullable=False),
    Column("model_kind", String(32), nullable=False),
    Column("p10", Float, nullable=False),
    Column("p50", Float, nullable=False),
    Column("p90", Float, nullable=False),
    Column("created_at", String(32), nullable=False),
)

# The documented contract and the real tables must agree.
assert tuple(prediction_log.c.keys()) == PREDICTION_LOG_COLUMNS
assert tuple(outcomes.c.keys()) == OUTCOME_COLUMNS


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(value: str) -> datetime:
    """Parse a stored timestamp (``now_iso`` format, ``Z`` or an offset) to a timezone-aware UTC datetime.

    Everything the store writes is UTC. A value with no offset is read as UTC (never as local time), so a stored
    timestamp can never be mixed up with a naive local one.
    """
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _state_key(prefix: str, version: str, group: str) -> str:
    """``<prefix>:<version>:<group>`` for the key-value state (its key column holds 64 characters).

    A key that would not fit uses a short hash of the group instead, so it stays unique and fits; the common
    keys (for example ``aci:2.0.0:General|New Wing``) are the readable form.
    """
    key = f"{prefix}:{version}:{group}"
    if len(key) <= 64:
        return key
    return f"{prefix}:{version}:#{hashlib.sha256(group.encode('utf-8')).hexdigest()[:16]}"


def aci_key(version: str, group: str) -> str:
    """ACI working level of one model version and group (V4). Never the V3 version-less ``aci:alpha``."""
    return _state_key("aci", version, group)


def aci_hits_key(version: str, group: str) -> str:
    """How many times that working level was clipped at a bound (V4)."""
    return _state_key("acihit", version, group)


OFFSET_PREFIX = "bias:v4"       # V4 unit offsets: ``bias:v4:{model_version}:{unit}`` (the V3 keys are ``bias:{wing}``)


def offset_key(version: str, unit: str) -> str:
    """Key-value state of one (model version, unit): value = EWMA of the unit's log residuals, n = outcomes seen. A model
    swap changes the version, so the new model starts with no offsets by construction. ``unit`` comes from
    ``opd.calibration.shrinkage.clinic_unit`` (the one definition)."""
    return _state_key(OFFSET_PREFIX, version, unit)


SCHEMA_LOCK_KEY = 0x4F5044_5343_4845   # advisory-lock key of the schema creation step (an arbitrary constant, "OPD SCHE")


class DuplicateOutcome(Exception):
    """Feedback for this request was already recorded."""


def engine_options(url: str) -> dict:
    """Engine settings with timeouts, so an unreachable database fails in seconds instead of hanging a request.

    Postgres: libpq ``connect_timeout`` (seconds, passed through psycopg) and a bounded wait for a pooled
    connection. SQLite: the busy timeout.
    """
    if url.startswith("sqlite"):
        return {"connect_args": {"timeout": 5}}
    return {"pool_pre_ping": True, "pool_timeout": 5, "connect_args": {"connect_timeout": 3}}


class Store:
    def __init__(self, url: str):
        if url.startswith("sqlite:///") and ":memory:" not in url:
            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.url = url
        self.engine = create_engine(url, **engine_options(url))
        self._create_tables()

    def _create_tables(self) -> None:
        """Create the tables that are missing. Safe when several replicas start at once on a fresh database.

        Postgres: ``create_all`` checks which tables exist and then creates the rest; two sessions doing that at the same
        time both see "missing" and the slower one fails with ``UniqueViolation ... pg_type_typname_nsp_index`` (a
        duplicate-object error; found in the V4 container tests). A transaction-level advisory lock serialises the
        check-and-create: the second replica waits, then finds every table present and creates nothing. The lock is
        released when the transaction ends (also if the process dies), and it only affects this start-up step.
        SQLite (local use, tests): a single file, no concurrent start-up; unchanged.
        """
        if self.engine.dialect.name != "postgresql":
            metadata.create_all(self.engine)
            return
        with self.engine.begin() as conn:
            conn.execute(select(func.pg_advisory_xact_lock(SCHEMA_LOCK_KEY)))
            metadata.create_all(conn)

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(select(1))
            return True
        except Exception:  # noqa: BLE001 - any database failure means "not ready"
            return False

    # -- predictions ------------------------------------------------------------------------
    def log_prediction(self, record: dict, *, ignore_duplicates: bool = False) -> None:
        """Insert one prediction. ``ignore_duplicates`` makes a replay from the outbox idempotent."""
        values = {name: record[name] for name in PREDICTION_LOG_COLUMNS if name not in ("inputs",)}
        values["inputs"] = json.dumps(record["inputs"], default=str, sort_keys=True)
        with self.engine.begin() as conn:
            if ignore_duplicates:
                self._insert_ignore(conn, prediction_log, values)
            else:
                conn.execute(insert(prediction_log).values(**values))

    def get_prediction(self, request_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(prediction_log).where(
                prediction_log.c.request_id == request_id)).mappings().first()
        return dict(row) if row else None

    def log_shadow(self, request_id: str, version: str, kind: str, p10: float, p50: float,
                   p90: float) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(shadow_log).values(
                request_id=request_id, model_version=version, model_kind=kind, p10=p10, p50=p50,
                p90=p90, created_at=now_iso()))

    def log_challenger_v4(self, request_id: str, version: str, kind: str, p10: float, p50: float, p90: float,
                          estimate: float) -> None:
        """V4 shadow mode: the challenger's shown range and median for a request the champion served. One row per request."""
        with self.engine.begin() as conn:
            self._insert_ignore(conn, challenger_log_v4, {
                "request_id": request_id, "model_version": version, "model_kind": kind, "p10": p10, "p50": p50,
                "p90": p90, "estimate": estimate, "created_at": now_iso()})

    # -- outcomes ---------------------------------------------------------------------------
    def has_outcome(self, request_id: str) -> bool:
        with self.engine.connect() as conn:
            return conn.execute(select(outcomes.c.request_id).where(
                outcomes.c.request_id == request_id)).first() is not None

    def record_outcome(self, request_id: str, actual: float) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(outcomes).values(
                request_id=request_id, actual_wait_min=actual, created_at=now_iso()))

    # -- online state -----------------------------------------------------------------------
    def _insert_ignore(self, conn, table: Table, values: dict) -> None:
        dialect = self.engine.dialect.name
        if dialect == "postgresql":
            conn.execute(postgresql.insert(table).values(**values).on_conflict_do_nothing())
        elif dialect == "sqlite":
            conn.execute(sqlite.insert(table).values(**values).on_conflict_do_nothing())
        else:  # pragma: no cover
            conn.execute(insert(table).values(**values))

    def _fold_bias(self, conn, wing: str, error: float, lam: float, cap: float) -> float:
        key = f"bias:{wing}"
        self._insert_ignore(conn, online_state, {"key": key, "value": 0.0, "n": 0, "updated_at": now_iso()})
        row = conn.execute(select(online_state).where(online_state.c.key == key)
                           .with_for_update()).mappings().one()
        value = next_bias(row["value"], row["n"], error, lam, cap)
        conn.execute(update(online_state).where(online_state.c.key == key)
                     .values(value=value, n=row["n"] + 1, updated_at=now_iso()))
        return value

    ALPHA_KEY = "aci:alpha"

    def _fold_alpha(self, conn, alpha: float, gamma: float, missed: bool) -> None:
        """Adaptive conformal inference, shared by every replica: alpha_t <- alpha_t + gamma (alpha - err)."""
        self._insert_ignore(conn, online_state,
                            {"key": self.ALPHA_KEY, "value": alpha, "n": 0, "updated_at": now_iso()})
        row = conn.execute(select(online_state).where(online_state.c.key == self.ALPHA_KEY)
                           .with_for_update()).mappings().one()
        conn.execute(update(online_state).where(online_state.c.key == self.ALPHA_KEY)
                     .values(value=aci_update(row["value"], alpha, gamma, missed), n=row["n"] + 1,
                             updated_at=now_iso()))

    def alpha_state(self, default: float) -> float:
        """The working miscoverage level alpha_t (``default`` until the first feedback)."""
        with self.engine.connect() as conn:
            value = conn.execute(select(online_state.c.value).where(online_state.c.key == self.ALPHA_KEY)).scalar()
        return float(default if value is None else value)

    def update_bias(self, wing: str, error: float, lam: float, cap: float) -> float:
        """Fold one outcome into the wing's correction, atomically. Returns the new correction."""
        with self.engine.begin() as conn:
            return self._fold_bias(conn, wing, error, lam, cap)

    def record_feedback(self, request_id: str, actual: float, *, wing: str, error: float, lam: float, cap: float,
                        score: float, aci: tuple[float, float, bool] | None = None,
                        v4: dict | None = None) -> float:
        """The outcome, the wing correction and the conformal score in ONE transaction.

        Either all three happen or none do, and two requests answering the same prediction cannot both
        succeed: the second hits the primary key and gets ``DuplicateOutcome``. Returns the new correction.
        ``aci`` = (alpha, gamma, missed) also advances the shared adaptive level in the same transaction.

        ``v4`` (V4 profile only) adds, in the SAME transaction, the version- and group-keyed log-scale score and the
        bounded ACI state of that version and group: ``{"model_version", "group", "score", "aci": None | {"group",
        "alpha", "gamma", "missed", "alpha_t_min", "alpha_t_max"}, "offset": None | {"unit", "residual", "lam"},
        "offsets": None | [{"unit", "residual", "lam", "bound"}, ...]}``.
        ``offset`` folds one log residual into the unit's offset state in the same transaction (all-or-nothing); ``offsets``
        (hierarchy) does the same for each level, with the innovation clipped at ``bound``.
        """
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(outcomes).values(request_id=request_id, actual_wait_min=actual,
                                                     created_at=now_iso()))
                value = self._fold_bias(conn, wing, error, lam, cap)
                conn.execute(insert(conformal_scores).values(request_id=request_id, score=score,
                                                             created_at=now_iso()))
                if aci is not None:
                    self._fold_alpha(conn, alpha=aci[0], gamma=aci[1], missed=aci[2])
                if v4 is not None:
                    conn.execute(insert(conformal_scores_v4).values(
                        request_id=request_id, model_version=v4["model_version"], grp=v4["group"],
                        score=v4["score"], created_at=now_iso()))
                    if v4.get("offset"):
                        self._fold_offset_v4(conn, v4["model_version"], **v4["offset"])
                    if v4.get("offsets"):                         # hierarchy: one fold per location level, same transaction
                        self._fold_offsets_hier(conn, v4)
                    if v4.get("aci"):
                        self._fold_alpha_v4(conn, v4["model_version"], **v4["aci"])
        except IntegrityError:
            raise DuplicateOutcome(request_id) from None
        return value

    def _locked_offset_row(self, conn, version: str, unit: str):
        """The (version, unit) offset row, created if missing and locked for this transaction."""
        key = offset_key(version, unit)
        self._insert_ignore(conn, online_state, {"key": key, "value": 0.0, "n": 0, "updated_at": now_iso()})
        return conn.execute(select(online_state).where(online_state.c.key == key).with_for_update()).mappings().one()

    @staticmethod
    def _candidate_offset(value: float, n: int, residual: float, lam: float, bound: float | None) -> float:
        """The EWMA after one outcome; ``bound`` (hierarchy) clips the INNOVATION: the residual becomes ``m + clip(residual - m,
        -bound, +bound)`` with m the stored value; None = the residual as it is (the original behaviour)."""
        if bound is not None:
            residual = robust_innovation(value, residual, bound)
        return ewma_update(value, n, residual, lam)

    def _fold_offset_v4(self, conn, version: str, *, unit: str, residual: float, lam: float,
                        bound: float | None = None, scale: float = 1.0) -> None:
        """One log residual into the (version, unit) EWMA, under a row lock (two replicas cannot lose an update).

        ``bound`` (hierarchy) clips the INNOVATION under the lock (see ``_candidate_offset``). ``scale`` (hierarchy, total-move
        limiter) shrinks the update of the value: ``m_new = m + scale (m_candidate - m)``; n still grows by 1. 1.0 = no
        change of behaviour."""
        row = self._locked_offset_row(conn, version, unit)
        new = self._candidate_offset(row["value"], row["n"], residual, lam, bound)
        if scale != 1.0:
            new = row["value"] + scale * (new - row["value"])
        conn.execute(update(online_state).where(online_state.c.key == offset_key(version, unit))
                     .values(value=new, n=row["n"] + 1, updated_at=now_iso()))

    def _fold_offsets_hier(self, conn, v4: dict) -> None:
        """Hierarchy: every location level's fold, with the total-move limiter (Amendment V4-4, C2), in the caller's transaction.

        ``v4["offsets"]`` = ``[{"unit", "residual", "lam", "bound", "kappa"?}, ...]`` coarse to fine and ``v4["move_bound"]`` =
        B (optional). Without ``move_bound`` (or without kappas) each level is folded as before, unscaled. With it: every
        level's row is locked first (always in the same coarse to fine order), the would-be contribution of every level to
        the total offset (``hierarchical_offset``, so the duplicate-level rule applies) is computed before and after the
        candidate update, and if the TOTAL would move by more than B every level's update of m is scaled (``limit_total_move``;
        ``exact_move_scale`` closes the remainder that the growth of n alone causes). Writes ``total_offset_move`` (post minus
        pre total offset, after limiting) and ``offset_move_scale`` back into ``v4``, so the caller can report them."""
        version, parts, bound = v4["model_version"], v4["offsets"], v4.get("move_bound")
        if bound is None or any("kappa" not in part for part in parts):
            for part in parts:
                self._fold_offset_v4(conn, version, unit=part["unit"], residual=part["residual"], lam=part["lam"],
                                     bound=part.get("bound"))
            return
        keys = [part["unit"] for part in parts]
        kappas = [float(part["kappa"]) for part in parts]
        rows = [self._locked_offset_row(conn, version, key) for key in keys]
        before = {key: (float(row["value"]), int(row["n"])) for key, row in zip(keys, rows, strict=True)}
        candidate = {key: self._candidate_offset(float(row["value"]), int(row["n"]), part["residual"], part["lam"],
                                                 part.get("bound"))
                     for key, row, part in zip(keys, rows, parts, strict=True)}

        def total_after(scale: float) -> tuple[float, list[float]]:
            states = {key: (before[key][0] + scale * (candidate[key] - before[key][0]), before[key][1] + 1) for key in keys}
            return hierarchical_offset(states, keys, kappas)

        total_before, contribs_before = hierarchical_offset(before, keys, kappas)
        scale = limit_total_move(contribs_before, total_after(1.0)[1], bound)
        if scale < 1.0 and abs(total_after(scale)[0] - total_before) > bound + 1e-12:
            scale = exact_move_scale(total_after(0.0)[0] - total_before, total_after(1.0)[0] - total_before, bound)
        for part in parts:
            self._fold_offset_v4(conn, version, unit=part["unit"], residual=part["residual"], lam=part["lam"],
                                 bound=part.get("bound"), scale=scale)
        v4["offset_move_scale"] = scale
        v4["total_offset_move"] = total_after(scale)[0] - total_before

    def _fold_alpha_v4(self, conn, version: str, *, group: str, alpha: float, gamma: float, missed: bool,
                       alpha_t_min: float, alpha_t_max: float) -> None:
        """Bounded ACI for one (version, group), under a row lock; counts how often a bound was hit."""
        key = aci_key(version, group)
        self._insert_ignore(conn, online_state, {"key": key, "value": alpha, "n": 0, "updated_at": now_iso()})
        row = conn.execute(select(online_state).where(online_state.c.key == key).with_for_update()).mappings().one()
        new, hit = bounded_aci_update(row["value"], alpha, gamma, missed,
                                      alpha_t_min=alpha_t_min, alpha_t_max=alpha_t_max)
        conn.execute(update(online_state).where(online_state.c.key == key)
                     .values(value=new, n=row["n"] + 1, updated_at=now_iso()))
        if hit:
            hits_key = aci_hits_key(version, group)
            self._insert_ignore(conn, online_state, {"key": hits_key, "value": 0.0, "n": 0, "updated_at": now_iso()})
            counter = conn.execute(select(online_state).where(online_state.c.key == hits_key)
                                   .with_for_update()).mappings().one()
            conn.execute(update(online_state).where(online_state.c.key == hits_key)
                         .values(value=counter["value"] + 1.0, n=counter["n"] + 1, updated_at=now_iso()))

    # -- V4 calibration state (version- and group-keyed) -------------------------------------------------
    def v4_scores(self, version: str, group: str | None, limit: int) -> list[float]:
        """The newest ``limit`` V4 scores of one model version (one group, or every group when ``group`` is None),
        oldest first. Another version's scores are never returned."""
        statement = select(conformal_scores_v4.c.score).where(conformal_scores_v4.c.model_version == version)
        if group is not None:
            statement = statement.where(conformal_scores_v4.c.grp == group)
        with self.engine.connect() as conn:
            rows = conn.execute(statement.order_by(conformal_scores_v4.c.id.desc()).limit(limit)).all()
        return [float(r[0]) for r in reversed(rows)]

    def v4_score_rows(self, version: str, limit: int) -> list[tuple[str, float]]:
        """The newest ``limit`` ``(group, score)`` rows of one model version, oldest first (hierarchy: each row feeds its chain)."""
        statement = select(conformal_scores_v4.c.grp, conformal_scores_v4.c.score).where(
            conformal_scores_v4.c.model_version == version).order_by(conformal_scores_v4.c.id.desc()).limit(limit)
        with self.engine.connect() as conn:
            rows = conn.execute(statement).all()
        return [(str(r[0]), float(r[1])) for r in reversed(rows)]

    def v4_groups(self, version: str) -> list[str]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(conformal_scores_v4.c.grp).where(
                conformal_scores_v4.c.model_version == version).distinct()).all()
        return sorted(r[0] for r in rows)

    def v4_group_count(self, version: str, group: str) -> int:
        with self.engine.connect() as conn:
            return int(conn.execute(select(func.count()).select_from(conformal_scores_v4).where(
                conformal_scores_v4.c.model_version == version, conformal_scores_v4.c.grp == group)).scalar())

    def _state_values(self, keys: dict[str, str]) -> dict[str, float]:
        """``{group: value}`` for the state keys that exist (``keys`` maps state key to group)."""
        if not keys:
            return {}
        with self.engine.connect() as conn:
            rows = conn.execute(select(online_state.c.key, online_state.c.value)
                                .where(online_state.c.key.in_(list(keys)))).all()
        return {keys[k]: float(v) for k, v in rows}

    def v4_alpha_state(self, version: str, groups: list[str], default: float) -> dict[str, float]:
        """Working level alpha_t of each requested group (``default`` where no feedback has arrived yet)."""
        found = self._state_values({aci_key(version, g): g for g in groups})
        return {g: found.get(g, float(default)) for g in groups}

    def v4_bound_hits(self, version: str, groups: list[str]) -> dict[str, int]:
        """How many times each group's alpha_t was clipped at a bound."""
        found = self._state_values({aci_hits_key(version, g): g for g in groups})
        return {g: int(found.get(g, 0)) for g in groups}

    def v4_offset_state(self, version: str, units: list[str]) -> dict[str, tuple[float, int]]:
        """``{unit: (EWMA of log residuals, n)}`` for the units that have state under this model version (others are
        absent: n = 0, offset 0)."""
        keys = {offset_key(version, u): u for u in units}
        with self.engine.connect() as conn:
            rows = conn.execute(select(online_state.c.key, online_state.c.value, online_state.c.n)
                                .where(online_state.c.key.in_(list(keys)))).all()
        return {keys[k]: (float(v), int(n)) for k, v, n in rows}

    def bias_map(self) -> dict[str, float]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(online_state.c.key, online_state.c.value)
                                .where(online_state.c.key.like("bias:%"))
                                .where(~online_state.c.key.like(f"{OFFSET_PREFIX}:%"))).all()   # V4 offsets are not wing corrections
        return {key.removeprefix("bias:"): float(value) for key, value in rows}

    def bias_state(self) -> dict[str, tuple[float, int]]:
        """``{wing: (stored correction, outcomes seen)}``: the same rows as ``bias_map`` plus ``n``. Read-only; the V4 profile
        uses ``n`` to shrink the applied correction (``pipeline.WING_BIAS_SHRINK_N0``). The stored values never change."""
        with self.engine.connect() as conn:
            rows = conn.execute(select(online_state.c.key, online_state.c.value, online_state.c.n)
                                .where(online_state.c.key.like("bias:%"))
                                .where(~online_state.c.key.like(f"{OFFSET_PREFIX}:%"))).all()
        return {key.removeprefix("bias:"): (float(value), int(n)) for key, value, n in rows}

    def add_conformal_score(self, request_id: str, score: float) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(conformal_scores).values(
                request_id=request_id, score=score, created_at=now_iso()))

    def recent_conformal_scores(self, limit: int) -> list[float]:
        """The newest ``limit`` scores, oldest first."""
        with self.engine.connect() as conn:
            rows = conn.execute(select(conformal_scores.c.score)
                                .order_by(conformal_scores.c.id.desc()).limit(limit)).all()
        return [float(r[0]) for r in reversed(rows)]

    # -- reporting --------------------------------------------------------------------------
    def joined_outcomes(self) -> pd.DataFrame:
        statement = select(prediction_log, outcomes.c.actual_wait_min).join(
            outcomes, outcomes.c.request_id == prediction_log.c.request_id)
        with self.engine.connect() as conn:
            return pd.read_sql(statement, conn)

    def monitor_rows(self, limit: int) -> pd.DataFrame:
        """The newest ``limit`` predictions with their outcome (NaN ``actual_wait_min`` when none yet), for the V4 monitor."""
        statement = (
            select(prediction_log.c.request_id, prediction_log.c.created_at, prediction_log.c.inputs,
                   prediction_log.c.wing, prediction_log.c.p10, prediction_log.c.p90, prediction_log.c.estimate,
                   prediction_log.c.model_version, prediction_log.c.model_kind, outcomes.c.actual_wait_min,
                   outcomes.c.created_at.label("outcome_at"))
            .join(outcomes, outcomes.c.request_id == prediction_log.c.request_id, isouter=True)
            .order_by(prediction_log.c.created_at.desc(), prediction_log.c.request_id.desc()).limit(limit))
        with self.engine.connect() as conn:
            return pd.read_sql(statement, conn)

    def shadow_joined_v4(self) -> pd.DataFrame:
        """Champion (as served) and challenger (shadow) per request, with the outcome where there is one."""
        statement = (
            select(prediction_log.c.request_id, prediction_log.c.created_at,
                   prediction_log.c.p10, prediction_log.c.p50, prediction_log.c.p90, prediction_log.c.estimate,
                   prediction_log.c.model_version.label("champion_version"),
                   challenger_log_v4.c.p10.label("challenger_p10"), challenger_log_v4.c.p50.label("challenger_p50"),
                   challenger_log_v4.c.p90.label("challenger_p90"),
                   challenger_log_v4.c.estimate.label("challenger_estimate"),
                   challenger_log_v4.c.model_version.label("challenger_version"), outcomes.c.actual_wait_min)
            .join(challenger_log_v4, challenger_log_v4.c.request_id == prediction_log.c.request_id)
            .join(outcomes, outcomes.c.request_id == prediction_log.c.request_id, isouter=True))
        with self.engine.connect() as conn:
            return pd.read_sql(statement, conn)

    def shadow_joined(self) -> pd.DataFrame:
        statement = (
            select(prediction_log.c.request_id, prediction_log.c.p50_raw, prediction_log.c.estimate,
                   prediction_log.c.model_version.label("champion_version"),
                   shadow_log.c.p50.label("shadow_p50"),
                   shadow_log.c.model_version.label("shadow_version"),
                   outcomes.c.actual_wait_min)
            .join(shadow_log, shadow_log.c.request_id == prediction_log.c.request_id)
            .join(outcomes, outcomes.c.request_id == prediction_log.c.request_id, isouter=True))
        with self.engine.connect() as conn:
            return pd.read_sql(statement, conn)

    def counts(self) -> dict[str, int]:
        with self.engine.connect() as conn:
            return {
                "predictions": int(conn.execute(select(func.count()).select_from(prediction_log)).scalar()),
                "outcomes": int(conn.execute(select(func.count()).select_from(outcomes)).scalar()),
            }

    def logged_inputs(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            rows = conn.execute(select(prediction_log.c.inputs)).all()
        return pd.DataFrame([json.loads(r[0]) for r in rows])
