"""``opd.cli.hierarchy_r``: hand-computed sigma, determinism, and the refusal of every non-development window (2026-07)."""

import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest

from opd.cli import hierarchy_r

# Residuals r = log(actual + 1) - log(p50 + 1) are built exactly: p50 = expm1(0.5), actual = expm1(0.5 + r).
GROUPS = [("Old Wing", "Orthopaedics", [0.1, 0.3, 0.5]), ("New Wing", "Paediatrics", [1.0, 1.2, 1.4])]
# group means 0.3 and 1.2 -> centred -0.2, 0, 0.2 in both groups -> sum of squares 4 * 0.04 = 0.16, ddof 1: 0.16 / 5 = 0.032
EXPECTED_SIGMA = math.sqrt(0.032)


def make_csv(path, extra=True):
    rows = []
    for wing, dept, residuals in GROUPS:
        for i, r in enumerate(residuals):
            rows.append(("hybrid", "2026-04" if i == 0 else "2026-05", wing, dept, float(np.expm1(0.5 + r)), float(np.expm1(0.5))))
    if extra:                                                     # rows that must be ignored: 2026-07, another candidate
        rows.append(("hybrid", "2026-07", "Old Wing", "Orthopaedics", 500.0, 1.0))
        rows.append(("hybrid_conformal", "2026-05", "Old Wing", "Orthopaedics", 500.0, 1.0))
    pd.DataFrame(rows, columns=["candidate", "window", "wing", "department", "actual", "p50"]).to_csv(path, index=False)
    return path


@pytest.fixture()
def inputs(tmp_path):
    r_file = tmp_path / "shrinkage_r.json"
    r_file.write_text(json.dumps({"r": 0.6546527859653201}), encoding="utf-8")
    return make_csv(tmp_path / "bench.csv"), r_file, tmp_path / "out" / "hierarchy_r.json"


def test_sigma_is_the_hand_computed_within_group_sd_and_extra_rows_are_ignored(inputs, tmp_path):
    csv, r_file, out = inputs
    payload = hierarchy_r.compute(csv, r_file, root=tmp_path)
    assert payload["sigma"] == pytest.approx(EXPECTED_SIGMA, abs=1e-12) and payload["n_residuals"] == 6
    assert payload["r"] == 0.6546527859653201 and payload["c"] == 3.0 and payload["kappa_s"] == 25
    assert payload["windows"] == ["2026-04", "2026-05", "2026-06"]
    assert payload["source_csv_sha256"] == hashlib.sha256(csv.read_bytes()).hexdigest()
    assert payload["r_source"] == "shrinkage_r.json"


def test_the_file_is_deterministic_sorted_and_ends_with_a_newline(inputs):
    csv, r_file, out = inputs
    argv = ["--csv", str(csv), "--r-file", str(r_file), "--out", str(out)]
    assert hierarchy_r.main(argv) == 0
    first = out.read_bytes()
    assert hierarchy_r.main(argv) == 0
    assert out.read_bytes() == first and first.endswith(b"\n") and not first.endswith(b"\n\n")
    data = json.loads(first)
    assert list(data) == sorted(data) and data["sigma"] == pytest.approx(EXPECTED_SIGMA, abs=1e-12)
    assert set(data) == {"r", "sigma", "c", "kappa_s", "n_residuals", "windows", "source_csv_sha256", "r_source", "note"}


@pytest.mark.parametrize("windows", [["2026-07"], ["2026-06", "2026-07"], ["2026-03"], []])
def test_any_window_outside_the_development_windows_is_refused_before_the_file_is_read(inputs, windows, capsys):
    csv, r_file, out = inputs
    csv.unlink()                                                   # proves the check runs before any file is opened
    with pytest.raises(hierarchy_r.Refused):
        hierarchy_r.compute(csv, r_file, windows)
    code = hierarchy_r.main(["--csv", str(csv), "--r-file", str(r_file), "--out", str(out), "--windows", *windows]) if windows else 2
    assert code == 2 and not out.exists()
