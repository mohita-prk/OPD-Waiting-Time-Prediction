"""Append-only ledger of evaluation events (protocol registered, selection frozen, final test run).

The ledger is how the project proves it did not tune on its final month: every decision point writes a
hash of the protocol and of the frozen code/config/data tree, and entries are never edited or removed.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from opd.config import project_root

LEDGER_RELATIVE = Path("results/evaluation/ledger.json")
FROZEN_GLOBS: tuple[str, ...] = (
    "src/opd/data/**/*.py", "src/opd/features/**/*.py", "src/opd/models/**/*.py",
    "src/opd/calibration/**/*.py", "src/opd/evaluation/**/*.py", "src/opd/serving/candidates.py",
    "src/opd/cli/train.py", "src/opd/cli/benchmark.py", "src/opd/cli/final_test.py",
    "config/*.yaml", "config/v4/*.yaml",      # the V4 constants are part of the frozen tree
    "data/v2/labelled.csv",
    "models/champion/manifest.json",         # selection reads its tuned settings from here
)
LEGACY_EVENTS = ("protocol_registered", "protocol_amended", "synthetic_data_registered", "selection_frozen",
                 "final_test_run")
V4_EVENTS = ("dataset_registered", "external_data_sealed", "non_regression_run", "v4_final_run",
             "protocol_registered_v4", "shrinkage_r_frozen")
EVENTS = LEGACY_EVENTS + V4_EVENTS
# V4 runs may only be logged once the V4 protocol is registered (the protocol must exist before any modelling result)
NEEDS_V4_PROTOCOL = ("non_regression_run", "v4_final_run", "shrinkage_r_frozen")
# shrinkage_r_frozen (S4): the variance-component ratio r = tau^2/sigma^2 of the unit offsets, estimated on development data
# only and then frozen. Its details must carry r, the sha256 of the file r was written to, and the data statement.
SHRINKAGE_DETAIL_FIELDS = ("r", "source_file_sha256", "development_data_statement")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_sha256(root: Path | None = None, patterns: tuple[str, ...] = FROZEN_GLOBS) -> str:
    """SHA-256 over sorted relative path + bytes of every file matching the patterns."""
    root = Path(root) if root else project_root()
    files = sorted({p for pattern in patterns for p in root.glob(pattern) if p.is_file()})
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def ledger_path(root: Path | None = None) -> Path:
    return (Path(root) if root else project_root()) / LEDGER_RELATIVE


def read(root: Path | None = None) -> list[dict]:
    path = ledger_path(root)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


class FinalAccessError(PermissionError):
    """Final-role data was requested outside the final stage, or before the V4 protocol was registered."""


def has_event(event: str, root: Path | None = None) -> bool:
    return any(entry.get("event") == event for entry in read(root))


def require_final_access(what: str, stage: str, root: Path | None = None) -> None:
    """Raise unless ``stage == 'final'`` and the ledger already holds ``protocol_registered_v4``."""
    if stage != "final":
        raise FinalAccessError(f"{what} is final-test data: it can only be read with stage='final' (got {stage!r})")
    if not has_event("protocol_registered_v4", root):
        raise FinalAccessError(f"{what} is final-test data: the ledger has no protocol_registered_v4 entry yet")


def _check_shrinkage_details(details: dict | None, entries: list[dict]) -> None:
    detail = details or {}
    missing = [f for f in SHRINKAGE_DETAIL_FIELDS if detail.get(f) in (None, "")]
    if missing:
        raise ValueError(f"shrinkage_r_frozen needs details {list(SHRINKAGE_DETAIL_FIELDS)}; missing {missing}")
    r = detail["r"]
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0.0 <= float(r) < float("inf"):
        raise ValueError(f"shrinkage_r_frozen: r must be a finite number >= 0, got {r!r}")
    digest = detail["source_file_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("shrinkage_r_frozen: source_file_sha256 must be 64 lowercase hex characters")
    if not isinstance(detail["development_data_statement"], str):
        raise ValueError("shrinkage_r_frozen: development_data_statement must be text")
    if any(e.get("event") == "shrinkage_r_frozen" for e in entries):
        raise ValueError("shrinkage_r_frozen is already in the ledger: r is frozen once")


def append(event: str, *, sha256_of_protocol: str, sha256_frozen_tree: str = "",
           months_read: list[int] | None = None, reason: str = "", root: Path | None = None,
           details: dict | None = None) -> dict:
    """Add one entry. Existing entries are never changed.

    ``details`` (V4 events only) carries event-specific facts such as the data set name, the year or file hashes; it is
    left out of the entry when not given, so entries of the earlier events keep their exact shape.
    """
    if event not in EVENTS:
        raise ValueError(f"unknown ledger event {event!r}; expected one of {EVENTS}")
    entries = read(root)
    if event in V4_EVENTS and not sha256_of_protocol:
        raise ValueError(f"ledger event {event!r} needs a non-empty sha256_of_protocol")
    if details is not None and event not in V4_EVENTS:
        raise ValueError(f"details are only allowed on V4 events, not on {event!r}")
    if event in NEEDS_V4_PROTOCOL and not any(e.get("event") == "protocol_registered_v4" for e in entries):
        raise ValueError(f"ledger event {event!r} needs protocol_registered_v4 to be logged first")
    if event == "v4_final_run":
        data_set = (details or {}).get("dataset")
        if not data_set:
            raise ValueError("v4_final_run needs details['dataset']: each final data set is read once")
        if any(e.get("event") == event and (e.get("details") or {}).get("dataset") == data_set for e in entries):
            raise ValueError(f"final data set {data_set!r} was already read: a v4_final_run is logged once per data set")
    if event == "shrinkage_r_frozen":
        _check_shrinkage_details(details, entries)
    if event == "protocol_registered_v4" and any(e.get("event") == event for e in entries):
        raise ValueError("protocol_registered_v4 is already in the ledger")
    entry = {"time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "event": event,
             "sha256_of_protocol": sha256_of_protocol, "sha256_frozen_tree": sha256_frozen_tree,
             "months_read": months_read or [], "reason": reason}
    if details is not None:
        entry["details"] = details
    path = ledger_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries + [entry], indent=2) + "\n", encoding="utf-8")
    return entry
