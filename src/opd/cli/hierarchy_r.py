"""Write ``results/v4/hierarchy_r.json``: the constants of the V4-3 hierarchy (Amendment V4-3), estimated once from development data.

    python -m opd.cli.hierarchy_r [--csv ...] [--r-file ...] [--out ...]

``sigma`` is the clinic's within-group log-residual sd. The residual is ``to_log(actual) - to_log(p50)`` (``shrinkage.to_log``,
log(y + 1)) of the candidate ``hybrid`` (the raw hybrid, before conformal and online correction) in the development windows
2026-04, 2026-05 and 2026-06 of ``results/benchmarks/benchmark_predictions.csv``. Each residual has its (wing, department) group
mean subtracted, and sigma is the sample standard deviation (ddof = 1) of the centred residuals.

``r`` is copied from the frozen ``results/v4/shrinkage_r.json`` (its path is recorded), ``c`` = 3 and ``kappa_s`` = 25 are the
declared constants. The window 2026-07 (used by the e2e replay and the stress run) is NEVER read: any window outside the
development windows is refused before the file is opened. The output is deterministic (sorted keys, no timestamp).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from opd.calibration.shrinkage import to_log
from opd.config import project_root

CANDIDATE = "hybrid"
DEV_WINDOWS = ("2026-04", "2026-05", "2026-06")
C = 3.0
KAPPA_S = 25
CSV_DEFAULT = "results/benchmarks/benchmark_predictions.csv"
R_DEFAULT = "results/v4/shrinkage_r.json"
OUT_DEFAULT = "results/v4/hierarchy_r.json"
NOTE = ("sigma = within-(wing, department)-group sd (ddof 1) of log((actual + 1) / (p50 + 1)) for the raw hybrid in the "
        "development windows 2026-04 to 2026-06 only; r is copied from the frozen shrinkage_r.json; c and kappa_s are declared, not tuned")


class Refused(Exception):
    """A refusal with a message (never a stack trace)."""


def check_windows(windows) -> list[str]:
    """Only development windows are accepted; 2026-07 (and anything else) is refused before any file is read."""
    windows = [str(w) for w in windows]
    bad = sorted(set(windows) - set(DEV_WINDOWS))
    if bad or not windows:
        raise Refused(f"refused: windows {bad or windows} are not development windows; only {list(DEV_WINDOWS)} may be read "
                      f"(2026-07 belongs to the e2e replay and the stress run)")
    return sorted(set(windows))


def within_group_sigma(frame: pd.DataFrame) -> tuple[float, int]:
    """``(sigma, n)``: sample sd (ddof 1) of the log residuals after subtracting each (wing, department) group mean."""
    resid = to_log(frame["actual"].to_numpy(dtype=float)) - to_log(frame["p50"].to_numpy(dtype=float))
    series = pd.Series(resid, index=frame.index)
    centred = series - series.groupby([frame["wing"], frame["department"]]).transform("mean")
    if len(centred) < 2:
        raise Refused("refused: need at least 2 residuals to estimate sigma")
    return float(np.std(centred.to_numpy(dtype=float), ddof=1)), int(len(centred))


def _recorded_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def compute(csv_path: Path, r_file: Path, windows=DEV_WINDOWS, root: Path | None = None) -> dict:
    """The payload of ``hierarchy_r.json`` (pure given its inputs)."""
    windows = check_windows(windows)                           # before any file is opened
    root = Path(root) if root else project_root()
    frozen = json.loads(Path(r_file).read_text(encoding="utf-8"))
    r = float(frozen["r"])
    frame = pd.read_csv(csv_path)
    frame = frame[(frame["candidate"] == CANDIDATE) & (frame["window"].isin(windows))]
    if frame.empty:
        raise Refused(f"refused: no rows for candidate {CANDIDATE!r} in windows {windows}")
    sigma, n = within_group_sigma(frame)
    return {"r": r, "sigma": sigma, "c": C, "kappa_s": KAPPA_S, "n_residuals": n, "windows": windows,
            "source_csv_sha256": hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
            "r_source": _recorded_path(Path(r_file), root), "note": NOTE}


def render(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=CSV_DEFAULT)
    parser.add_argument("--r-file", default=R_DEFAULT)
    parser.add_argument("--out", default=OUT_DEFAULT)
    parser.add_argument("--windows", nargs="+", default=list(DEV_WINDOWS))
    args = parser.parse_args(argv)
    root = project_root()

    def resolve(p: str) -> Path:
        return Path(p) if Path(p).is_absolute() else root / p

    try:
        payload = compute(resolve(args.csv), resolve(args.r_file), args.windows, root)
    except Refused as refusal:
        print(str(refusal), file=sys.stderr)
        return 2
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(render(payload).encode("utf-8"))
    print(json.dumps({"sigma": payload["sigma"], "c_sigma": payload["c"] * payload["sigma"], "r": payload["r"],
                      "n_residuals": payload["n_residuals"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
