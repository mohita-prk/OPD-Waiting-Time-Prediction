"""Switch the live model directory through the atomic pointer file (plan S6).

    python -m opd.cli.rollback --to previous [--reason TEXT]
    python -m opd.cli.rollback --to models/2026-12-01        # promote a directory; the old active becomes 'previous'

The pointer is ``$OPD_ACTIVE_POINTER`` or ``models/active.json`` (``--pointer`` overrides both). The target is loaded and
hash-checked before anything changes; a target that does not load is refused (exit 2) and the pointer stays as it was.
Every swap and every refusal is appended to ``$OPD_ROLLBACK_LOG`` or ``results/ops/rollback_log.jsonl`` (``--audit-log``
overrides both). With no pointer yet, the active model is the directory the API loads: ``$OPD_MODEL_DIR`` if set, else
``serving.model_dir`` of the configuration; that directory becomes 'previous' at the first promotion. The running API
picks the new pointer up on its next supervisor pass (about 5 seconds). Exit codes: 0 swapped, 2 refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from opd.config import load_config, project_root
from opd.registry import rollback


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opd.cli.rollback", description=__doc__.splitlines()[0])
    parser.add_argument("--to", required=True, help="'previous', or a model directory to promote")
    parser.add_argument("--pointer", type=Path, default=None, help="pointer file (default: $OPD_ACTIVE_POINTER or models/active.json)")
    parser.add_argument("--audit-log", type=Path, default=None, help="JSONL audit log (default: $OPD_ROLLBACK_LOG or results/ops/rollback_log.jsonl)")
    parser.add_argument("--reason", default="manual", help="free text recorded in the audit log")
    args = parser.parse_args(argv)

    root = project_root()
    pointer_file = args.pointer or rollback.pointer_path() or root / rollback.DEFAULT_POINTER
    audit_log = args.audit_log or rollback.audit_log_path(root=root)
    # what the API loads while no pointer exists: OPD_MODEL_DIR if set (as app.api.main does), else the configuration
    default_model_dir = rollback.served_model_dir(load_config(root)["serving"]["model_dir"])
    try:
        entry = rollback.swap(pointer_file, args.to, audit_log=audit_log, reason=args.reason, actor="cli",
                              default_model_dir=default_model_dir, root=root)
    except rollback.RollbackError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps(entry, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
