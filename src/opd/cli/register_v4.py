"""Register the V4 protocol in the evaluation ledger (run ONCE, after both protocol documents are final).

    python -I -m opd.cli.register_v4 [--base-folder "D:\\mohita project\\OPD-Waiting-Time-Prediction"]

It (a) records the sha256 of docs/EVALUATION_PROTOCOL_V4.md and of the amended docs/EVALUATION_PROTOCOL.md, (b) appends
``protocol_amended`` (Amendment 3) and ``protocol_registered_v4`` to the ledger, and (c) compares the base folder's
listing hash with the value recorded at V4 opening. The base folder is only READ; nothing is written there.
After this, the two documents must not change (a change shows as a hash mismatch).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from opd.config import project_root
from opd.evaluation import ledger

V4_DOC = Path("docs/EVALUATION_PROTOCOL_V4.md")
PROTOCOL_DOC = Path("docs/EVALUATION_PROTOCOL.md")
READY_LINE = "Registered hash: recorded in results/evaluation/ledger.json"
AMENDMENT_HEADING = "## Amendment 3"
V4_1_HEADING = "## Amendment V4-1"
V4_1_CLOSING_LINE = "Ledger event protocol_amended (Amendment V4-1): written by the implementer after this text is final."
V4_2_HEADING = "## Amendment V4-2"
V4_2_CLOSING_LINE = "Ledger event protocol_amended (Amendment V4-2): written by the implementer after this text is final."
BASE_FOLDER = Path(r"D:\mohita project\OPD-Waiting-Time-Prediction")
BASE_FOLDER_HASH = "b188aeb55c5dab703000a599cad05d32761d3220913264ffbcdb8d8b1055529c"
BASE_FOLDER_FILES = 118


def base_folder_hash(folder: Path) -> tuple[str, int]:
    """Same as ``find . -type f -not -path './.git/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum`` (GNU
    sha256sum binary-mode lines ``<hash> *./<path>``, paths sorted bytewise). Only reads the files."""
    folder = Path(folder)
    entries = []
    for path in folder.rglob("*"):
        relative = path.relative_to(folder).as_posix()
        if path.is_file() and relative != ".git" and not relative.startswith(".git/"):
            entries.append(("./" + relative).encode("utf-8"))
    lines = []
    for name in sorted(entries):
        digest = hashlib.sha256((folder / name.decode("utf-8")[2:]).read_bytes()).hexdigest()
        lines.append(f"{digest} *".encode() + name + b"\n")
    return hashlib.sha256(b"".join(lines)).hexdigest(), len(entries)


def check_ready(root: Path) -> None:
    v4, protocol = root / V4_DOC, root / PROTOCOL_DOC
    if not v4.is_file() or not protocol.is_file():
        raise SystemExit("both protocol documents must exist before registration")
    if READY_LINE not in v4.read_text(encoding="utf-8"):
        raise SystemExit(f"{V4_DOC} is not final: the line {READY_LINE!r} is missing")
    if AMENDMENT_HEADING not in protocol.read_text(encoding="utf-8"):
        raise SystemExit(f"{PROTOCOL_DOC} has no Amendment 3 yet")


def register(root: Path | None = None, base_folder: Path | None = BASE_FOLDER) -> dict:
    root = Path(root) if root else project_root()
    check_ready(root)
    if ledger.has_event("protocol_registered_v4", root):
        raise SystemExit("protocol_registered_v4 is already in the ledger: registration is done once")
    v4_hash = ledger.file_sha256(root / V4_DOC)
    protocol_hash = ledger.file_sha256(root / PROTOCOL_DOC)
    tree = ledger.tree_sha256(root)
    base = {"checked": False}
    if base_folder is not None and Path(base_folder).is_dir():
        digest, count = base_folder_hash(Path(base_folder))
        base = {"checked": True, "sha256": digest, "files": count,
                "matches_recorded": digest == BASE_FOLDER_HASH and count == BASE_FOLDER_FILES}
    amended = ledger.append(
        "protocol_amended", sha256_of_protocol=protocol_hash, sha256_frozen_tree=tree, root=root,
        reason="Amendment 3: V3 closed and V4 opened (docs/EVALUATION_PROTOCOL.md, hash of the amended file); frozen tree "
               "hash is the tree at registration; base-folder listing recorded at V4 opening "
               f"{BASE_FOLDER_HASH} over {BASE_FOLDER_FILES} files, compared now: {base}")
    registered = ledger.append(
        "protocol_registered_v4", sha256_of_protocol=v4_hash, sha256_frozen_tree=tree, root=root,
        reason="V4 protocol registered before any V4 modelling (docs/EVALUATION_PROTOCOL_V4.md)",
        details={"amended_protocol_sha256": protocol_hash, "base_folder": base})
    return {"protocol_v4_sha256": v4_hash, "protocol_amended_sha256": protocol_hash, "frozen_tree_sha256": tree,
            "base_folder": base, "events": [amended["event"], registered["event"]]}


AMENDMENTS = {
    "V4-1": (V4_1_HEADING, V4_1_CLOSING_LINE,
             "Amendment V4-1 (docs/EVALUATION_PROTOCOL_V4.md, hash of the file including the amendment): hospital-grouped "
             "cross-conformal calibration, S2-diag, reporting corrections; recorded before any rerun of the calibration check"),
    "V4-2": (V4_2_HEADING, V4_2_CLOSING_LINE,
             "Amendment V4-2 (docs/EVALUATION_PROTOCOL_V4.md, hash of the file including the amendment): the single final read "
             "reports all candidates descriptively; the headline decision (B0, no candidate adopted) is not changed by final "
             "results; recorded before any final-stage read"),
}


def register_amendment(name: str, root: Path | None = None) -> dict:
    """Append one ``protocol_amended`` event for amendment ``name`` ("V4-1" or "V4-2"; append-only, earlier entries untouched).

    Records the sha256 of docs/EVALUATION_PROTOCOL_V4.md as it is now. Needs protocol_registered_v4 to be in the ledger and the
    amendment text to be final (its heading and closing line present). Each amendment is recorded once.
    """
    heading, closing, reason = AMENDMENTS[name]
    root = Path(root) if root else project_root()
    v4 = root / V4_DOC
    if not v4.is_file():
        raise SystemExit(f"{V4_DOC} must exist")
    text = v4.read_text(encoding="utf-8")
    if heading not in text or closing not in text:
        raise SystemExit(f"{V4_DOC} has no final Amendment {name}: the heading or the closing line is missing")
    if not ledger.has_event("protocol_registered_v4", root):
        raise SystemExit(f"protocol_registered_v4 must be in the ledger before Amendment {name}")
    if any(e.get("event") == "protocol_amended" and f"Amendment {name} " in e.get("reason", "") for e in ledger.read(root)):
        raise SystemExit(f"Amendment {name} is already in the ledger as protocol_amended: it is recorded once")
    v4_hash = ledger.file_sha256(v4)
    before = ledger.ledger_path(root).read_bytes()
    entry = ledger.append("protocol_amended", sha256_of_protocol=v4_hash, sha256_frozen_tree=ledger.tree_sha256(root), root=root,
                          reason=reason)
    after = ledger.ledger_path(root).read_bytes()
    return {"amendment": name, "protocol_v4_sha256": v4_hash, "ledger_sha256_before": hashlib.sha256(before).hexdigest(),
            "ledger_sha256_after": hashlib.sha256(after).hexdigest(), "prefix_identical": prefix_is_identical(before, after),
            "entries_before": len(json.loads(before)), "entries_after": len(json.loads(after)), "entry": entry}


def register_amendment_v4_1(root: Path | None = None) -> dict:
    """Amendment V4-1 (kept under its old name)."""
    return register_amendment("V4-1", root)


def register_amendment_v4_2(root: Path | None = None) -> dict:
    """Amendment V4-2: the final read reports all candidates descriptively; the headline decision is not changed."""
    return register_amendment("V4-2", root)


def prefix_is_identical(before: bytes, after: bytes) -> bool:
    """The old ledger text, without its closing bracket, is a byte-identical prefix of the new text."""
    return after.startswith(before.rstrip()[:-1].rstrip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-folder", type=Path, default=BASE_FOLDER)
    parser.add_argument("--amendment", choices=sorted(AMENDMENTS), default=None,
                        help="record an amendment (V4-1 or V4-2) as a protocol_amended ledger event (instead of the initial registration)")
    args = parser.parse_args(argv)
    if args.amendment:
        for key, value in register_amendment(args.amendment).items():
            print(f"{key}: {value}")
        return 0
    result = register(base_folder=args.base_folder)
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0 if result["base_folder"].get("matches_recorded", True) else 1


if __name__ == "__main__":
    sys.exit(main())
