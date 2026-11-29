"""Which model directory is live, and how to go back (plan S6).

``models/active.json`` (or the file named by ``OPD_ACTIVE_POINTER``) is a small JSON pointer:

    {"schema": 1, "active": "models/champion", "previous": "models/2026-10-01", "canary_enabled": true,
     "updated_at": "2026-11-28T10:00:00Z", "reason": "..."}

Paths are relative to the project root (or absolute). With NO pointer the API loads ``serving.model_dir`` exactly as before.
A swap writes a temporary file in the same directory, flushes and fsyncs it, then ``os.replace`` it over the pointer: a reader
sees the old file or the new one, never half of either, and a crash between the two steps leaves the old pointer in place.
Before swapping, the target directory is loaded (manifest, model hash, calibration hash, library versions); a target that
does not load is refused and nothing changes. Every swap and every refusal appends one line to a JSONL audit log.

Version-keyed serving state (scores, ACI levels, unit offsets all carry the model version) means nothing leaks across a swap.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from opd.config import project_root
from opd.registry import manifest as manifest_io

POINTER_ENV = "OPD_ACTIVE_POINTER"
AUDIT_LOG_ENV = "OPD_ROLLBACK_LOG"
MODEL_DIR_ENV = "OPD_MODEL_DIR"
AUTO_ROLLBACK_ENV = "OPD_AUTO_ROLLBACK"
DEFAULT_POINTER = Path("models") / "active.json"
DEFAULT_AUDIT_LOG = Path("results") / "ops" / "rollback_log.jsonl"
POINTER_SCHEMA = 1
COVERAGE_LOW = "coverage_low"        # the live monitor's alert code (opd.serving.live_monitor.COVERAGE_LOW)
CHALLENGER_ARM = "challenger"


class RollbackError(RuntimeError):
    """The swap was refused; nothing was changed."""


@dataclass(frozen=True)
class Pointer:
    active: str
    previous: str | None = None
    canary_enabled: bool = True
    updated_at: str = ""
    reason: str = ""

    def to_json(self) -> str:
        return json.dumps({"schema": POINTER_SCHEMA, "active": self.active, "previous": self.previous,
                           "canary_enabled": self.canary_enabled, "updated_at": self.updated_at,
                           "reason": self.reason}, indent=2, sort_keys=True) + "\n"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _absolute(path: str | Path, root: Path | None = None) -> Path:
    path = Path(path)
    return path if path.is_absolute() else (root or project_root()) / path


def pointer_path(env: Mapping[str, str] | None = None, *, default_if_present: bool = False) -> Path | None:
    """The pointer file: ``$OPD_ACTIVE_POINTER`` if set; else ``models/active.json`` when ``default_if_present`` and it
    exists; else None (no pointer: today's behaviour)."""
    env = os.environ if env is None else env
    explicit = env.get(POINTER_ENV)
    if explicit:
        return Path(explicit)
    default = _absolute(DEFAULT_POINTER)
    return default if default_if_present and default.is_file() else None


def audit_log_path(env: Mapping[str, str] | None = None, root: Path | None = None) -> Path:
    """The audit log: ``$OPD_ROLLBACK_LOG`` if set (a read-only image needs a writable place), else
    ``results/ops/rollback_log.jsonl`` under the project root."""
    env = os.environ if env is None else env
    explicit = env.get(AUDIT_LOG_ENV)
    return Path(explicit) if explicit else _absolute(DEFAULT_AUDIT_LOG, root)


def served_model_dir(configured: str | Path, env: Mapping[str, str] | None = None) -> str:
    """The directory the API loads while no pointer file exists: ``$OPD_MODEL_DIR`` if set (the API honours it before the
    configured ``serving.model_dir``), else the configured one. This is what the first promotion records as 'previous'."""
    env = os.environ if env is None else env
    return env.get(MODEL_DIR_ENV) or str(configured)


def read_pointer(path: Path) -> Pointer:
    """Parse and validate the pointer. Raises ``RollbackError`` if it is missing, unreadable or malformed."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RollbackError(f"pointer {path} cannot be read: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("active"), str) or not data["active"]:
        raise RollbackError(f"pointer {path} has no 'active' model directory")
    previous = data.get("previous")
    if previous is not None and (not isinstance(previous, str) or not previous):
        raise RollbackError(f"pointer {path} has an invalid 'previous'")
    return Pointer(active=data["active"], previous=previous, canary_enabled=bool(data.get("canary_enabled", True)),
                   updated_at=str(data.get("updated_at", "")), reason=str(data.get("reason", "")))


def active_dir(path: Path, root: Path | None = None) -> Path:
    return _absolute(read_pointer(path).active, root)


def write_pointer_atomic(path: Path, pointer: Pointer) -> None:
    """Write-then-rename. The temp file lives next to the pointer (same volume, so ``os.replace`` is atomic) and is removed
    if anything fails, so the pointer is either the old content or the new content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as temp:
            temp.write(pointer.to_json())
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def validate_model_dir(directory: Path) -> str:
    """Load the directory the way the API would (manifest, model hash, calibration hash, library version) and return its
    version. Raises ``RollbackError`` for a directory that does not load; the model is not kept."""
    try:
        _, manifest = manifest_io.load_model_dir(Path(directory))
    except Exception as error:  # noqa: BLE001 - any failure to load means the target is not safe to switch to
        raise RollbackError(f"{directory} does not load: {error}") from error
    return manifest.version


def append_audit(log_path: Path, entry: dict) -> None:
    """One JSON object per line, appended and fsynced. Creates the directory (``results/ops``) if needed."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"ts": _now(), **entry}, sort_keys=True) + "\n"
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _current_default(default_model_dir: str | Path | None) -> str | None:
    return str(default_model_dir) if default_model_dir else None


def swap(pointer_file: Path, target: str | None, *, audit_log: Path, reason: str, actor: str,
         validator: Callable[[Path], str] = validate_model_dir, default_model_dir: str | Path | None = None,
         root: Path | None = None) -> dict:
    """Make ``target`` ('previous' or a directory) the active model; the old active becomes 'previous'.

    ``default_model_dir`` is what the API loads when no pointer exists; it becomes 'previous' when the first pointer is
    created by naming a directory. Returns the audit entry. A refusal is audited too and raises ``RollbackError``.
    """
    pointer_file = Path(pointer_file)
    entry: dict = {"action": "rollback" if target in (None, "previous") else "promote", "actor": actor, "reason": reason,
                   "pointer": str(pointer_file)}
    try:
        current = read_pointer(pointer_file) if pointer_file.is_file() else None
        if target in (None, "previous"):
            if current is None or not current.previous:
                raise RollbackError("there is no previous model to roll back to")
            new_active, new_previous, canary = current.previous, current.active, False
        else:
            new_active = str(target)
            new_previous = current.active if current else _current_default(default_model_dir)
            canary = True
        entry.update({"from": current.active if current else _current_default(default_model_dir), "to": new_active})
        if new_active == (current.active if current else _current_default(default_model_dir)):
            raise RollbackError("the target is already the active model")
        entry["target_version"] = validator(_absolute(new_active, root))     # the target must load BEFORE anything changes
        write_pointer_atomic(pointer_file, Pointer(active=new_active, previous=new_previous, canary_enabled=canary,
                                                   updated_at=_now(), reason=reason))
    except RollbackError as error:
        append_audit(audit_log, {**entry, "outcome": "refused", "error": str(error)})
        raise
    except Exception as error:
        append_audit(audit_log, {**entry, "outcome": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    # the pointer has changed; an audit failure is reported to the caller but cannot undo the swap
    append_audit(audit_log, {**entry, "outcome": "swapped"})
    return entry


def rollback_to_previous(pointer_file: Path, audit_log: Path, *, reason: str = "manual rollback", actor: str = "cli",
                         validator: Callable[[Path], str] = validate_model_dir, root: Path | None = None) -> dict:
    """Swap active and previous. Also turns the canary off (a rollback means the challenger is not to be trusted)."""
    return swap(pointer_file, "previous", audit_log=audit_log, reason=reason, actor=actor, validator=validator, root=root)


def canary_coverage_alerts(report: dict) -> list[dict]:
    """Alerts in a monitor report that say the CHALLENGER arm's coverage is below the floor."""
    return [a for a in report.get("alerts", [])
            if a.get("code") == COVERAGE_LOW and (a.get("slice") or {}).get("arm") == CHALLENGER_ARM
            and (a.get("slice") or {}).get("level") == "version"]


def disable_canary(pointer_file: Path | None, audit_log: Path, *, reason: str, actor: str = "auto",
                   default_active: str | Path | None = None) -> dict:
    """Set ``canary_enabled`` to false in the pointer (same atomic write as a swap) and audit it as ``canary_disabled``.

    The ACTIVE model and the previous one are not touched: the champion keeps serving. If there is no pointer yet and
    ``default_active`` (the directory being served) is given, a pointer naming that same directory is created, so nothing
    changes except the canary flag. Raises ``RollbackError`` if there is nothing to write to; a canary that is already off
    is reported with ``already_disabled`` and writes nothing. With ``pointer_file`` None (a process pinned to one directory
    by OPD_MODEL_DIR) only the audit line is written and the caller must switch its own canary off."""
    entry: dict = {"action": "canary_disabled", "actor": actor, "reason": reason,
                   "pointer": None if pointer_file is None else str(pointer_file)}
    if pointer_file is None:
        append_audit(audit_log, {**entry, "outcome": "disabled"})
        return {**entry, "outcome": "disabled"}
    pointer_file = Path(pointer_file)
    if pointer_file.is_file():
        current = read_pointer(pointer_file)
    elif default_active is not None:
        current = Pointer(active=str(default_active))
    else:
        raise RollbackError("no pointer to record the canary flag in")
    if pointer_file.is_file() and not current.canary_enabled:
        return {**entry, "outcome": "already_disabled"}
    write_pointer_atomic(pointer_file, Pointer(active=current.active, previous=current.previous, canary_enabled=False,
                                               updated_at=_now(), reason=reason))
    entry["active"] = current.active
    append_audit(audit_log, {**entry, "outcome": "disabled"})
    return {**entry, "outcome": "disabled"}


def auto_disable_canary_if_bad(monitor: Callable[[], dict] | dict, *, pointer_file: Path | None = None,
                               audit_log: Path | None = None, env: Mapping[str, str] | None = None,
                               default_active: str | Path | None = None, root: Path | None = None) -> dict:
    """Automatic response to a bad canary: it NEVER swaps the active model. Only if ``OPD_AUTO_ROLLBACK=1`` AND the monitor
    reports a ``coverage_low`` alert for the challenger arm does it switch the canary off (``canary_enabled`` false in the
    pointer, audited as ``canary_disabled``), so the champion alone keeps serving. Going back to the previous model stays a
    manual ``python -m opd.cli.rollback --to previous``. ``monitor`` is a monitor report or a callable returning one (not
    called while the flag is off). Returns ``{"acted": bool, "reason": str, ...}``."""
    env = os.environ if env is None else env
    if env.get(AUTO_ROLLBACK_ENV) != "1":
        return {"acted": False, "reason": "disabled"}
    report = monitor() if callable(monitor) else monitor
    alerts = canary_coverage_alerts(report)
    if not alerts:
        return {"acted": False, "reason": "no canary coverage alert"}
    pointer_file = pointer_file or pointer_path(env, default_if_present=True)
    worst = min(alerts, key=lambda a: a["value"] if a["value"] is not None else 1.0)
    text = f"auto: canary coverage {worst['value']:.3f} < {worst['threshold']:.2f} (n={worst['n']}); canary disabled"
    try:
        entry = disable_canary(pointer_file, audit_log or audit_log_path(env, root), reason=text,
                               actor="auto", default_active=default_active)
    except RollbackError as error:
        return {"acted": False, "reason": f"refused: {error}"}
    if entry["outcome"] == "already_disabled":
        return {"acted": False, "reason": "canary already disabled"}
    return {"acted": True, "reason": text, "entry": entry}


auto_rollback_if_canary_bad = auto_disable_canary_if_bad      # the earlier name; it no longer swaps anything
