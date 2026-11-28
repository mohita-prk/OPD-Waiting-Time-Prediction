"""Loader for the CDC NHAMCS emergency-department public-use files (REAL data, US emergency visits).

The raw files are NOT part of this repository. They are downloaded from the CDC (see docs or review/NHAMCS_NOTES.md) into
a folder outside the project, found through the ``OPD_NHAMCS_DIR`` environment variable or ``<repo parent>/data_nhamcs``:

    raw/eddict2019.dct   Stata dictionary: exact column positions
    raw/ed19lab.txt      SAS labels: what each variable means
    extracted/ed2019     the fixed-width data file (46 MB, 19,481 records, 911 columns)

Other years (2020-2022, sealed final-test data, see ``opd.cli.seal_external``) live in their own folders
``sealed_<year>/{raw,extracted}`` next to those and are refused unless ``stage='final'`` and the evaluation ledger holds
``protocol_registered_v4``. Their dictionary is compared with ``config/v4/nhamcs_years.yaml`` before any data value is read.

Use terms (readme2019.txt): statistical reporting and analysis only; no attempt to identify people or hospitals; no
linking with identifiable data. The file is a multistage SAMPLE (hospitals, then a 4-week window per hospital, then a
systematic sample of visits). It is not a census of any hospital's queue, and national estimates need the weights.

Code meanings below were checked against the 2019 codebook (doc19-ed-508.pdf): WAITTIME is minutes from ED arrival to
first provider (physician/APRN/PA) contact, -9 blank, -7 not seen by a provider; IMMEDR 1-5 triage level, 0 no triage
reported, 7 no nursing triage, -9 blank, -8 unknown.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from opd.config import project_root

TARGET = "wait_min"
UNKNOWN_CODES = (-9, -8, -7)
BASE_YEAR = 2019
YEARS_CONFIG = Path("config") / "v4" / "nhamcs_years.yaml"
REQUIRED_VARIABLES = ("VMONTH", "VDAYR", "ARRTIME", "WAITTIME", "IMMEDR", "AGE", "SEX", "ARREMS", "INJURY", "HOSPCODE",
                      "REGION", "MSA", "PATWT")


class MappingError(ValueError):
    """A year's dictionary does not match the variable mapping the loader needs."""


def data_dir() -> Path:
    env = os.environ.get("OPD_NHAMCS_DIR")
    return Path(env) if env else project_root().parent / "data_nhamcs"


def paths(year: int = BASE_YEAR) -> tuple[Path, Path, Path]:
    """(dictionary, labels, data file). 2019 keeps the original folders; every other year has its own folder
    ``<data_dir>/sealed_<year>/{raw,extracted}`` (see opd.cli.seal_external)."""
    root = data_dir()
    if year == BASE_YEAR:
        return root / "raw" / "eddict2019.dct", root / "raw" / "ed19lab.txt", root / "extracted" / "ed2019"
    folder = root / f"sealed_{year}"
    return (folder / "raw" / f"eddict{year}.dct", folder / "raw" / f"ed{year % 100:02d}lab.txt",
            folder / "extracted" / f"ed{year}")


def available(year: int = BASE_YEAR) -> bool:
    return all(p.is_file() for p in paths(year))


def parse_dictionary(text: str) -> list[tuple[str, str, int, int]]:
    """(name, stata type, first column, last column), 1-based inclusive, from the text of a CDC Stata dictionary."""
    pattern = re.compile(r"^\s*(\w+)\s+(\w+)\s+(\d+)(?:-(\d+))?\s*$")
    rows = []
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            kind, name, first, last = match.groups()
            rows.append((name, kind, int(first), int(last or first)))
    return rows


def layout(year: int = BASE_YEAR) -> list[tuple[str, str, int, int]]:
    """(name, stata type, first column, last column), 1-based inclusive, from CDC's own dictionary file."""
    return parse_dictionary(paths(year)[0].read_text(encoding="latin-1"))


def labels(year: int = BASE_YEAR) -> dict[str, str]:
    out = {}
    for line in paths(year)[1].read_text(encoding="latin-1").splitlines():
        match = re.match(r'^\s*(\w+)\s*=\s*"(.*)"\s*$', line)
        if match:
            out[match.group(1)] = match.group(2)
    return out


def years_config(root: Path | None = None) -> dict:
    import yaml

    path = (root or project_root()) / YEARS_CONFIG
    return yaml.safe_load(path.read_text(encoding="utf-8"))["years"]


def mapping_problems(spec: list[tuple[str, str, int, int]], expected: dict) -> list[str]:
    """Differences between a parsed dictionary and the mapping the loader needs. Looks at the dictionary only."""
    problems = []
    seen = {name: (kind, first, last) for name, kind, first, last in spec}
    for name in REQUIRED_VARIABLES:
        if name not in expected:
            problems.append(f"{name}: not in the mapping config")
        elif name not in seen:
            problems.append(f"{name}: missing from the dictionary")
        else:
            want, (kind, first, last) = expected[name], seen[name]
            if (first, last) != (want["first"], want["last"]):
                problems.append(f"{name}: dictionary has columns {first}-{last}, loader needs {want['first']}-{want['last']}")
            if (kind == "str") != (want["type"] == "str"):
                problems.append(f"{name}: dictionary type {kind!r} is not the kind the loader needs ({want['type']!r})")
    return problems


def verify_mapping(year: int = BASE_YEAR, spec: list[tuple[str, str, int, int]] | None = None,
                   config: dict | None = None) -> None:
    """Raise MappingError unless the year's dictionary matches config/v4/nhamcs_years.yaml. Never reads data values."""
    config = config if config is not None else years_config()
    if year not in config:
        raise MappingError(f"year {year}: no mapping in {YEARS_CONFIG.as_posix()}")
    spec = spec if spec is not None else layout(year)
    problems = mapping_problems(spec, config[year]["variables"])
    record_length = max((last for *_, last in spec), default=0)
    if record_length != config[year].get("record_length", record_length):
        problems.append(f"record length {record_length} differs from the registered {config[year]['record_length']}")
    if problems:
        raise MappingError(f"NHAMCS {year} dictionary does not match the loader mapping: " + "; ".join(problems))


def _guard_year(year: int, stage: str, ledger_root: Path | None) -> None:
    """Years other than 2019 are final-test data: stage='final' plus a logged V4 protocol, then a mapping check."""
    if year == BASE_YEAR:
        return
    from opd.evaluation import ledger

    ledger.require_final_access(f"NHAMCS {year}", stage, ledger_root)
    verify_mapping(year)                      # before any data value, in particular WAITTIME, is read


@lru_cache(maxsize=4)
def _load_raw_cached(year: int = BASE_YEAR) -> pd.DataFrame:
    spec = layout(year)
    frame = pd.read_fwf(paths(year)[2], colspecs=[(first - 1, last) for _, _, first, last in spec],
                        names=[name for name, *_ in spec], header=None, dtype=str)
    for name, kind, *_ in spec:
        if kind != "str":
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def load_raw(year: int = BASE_YEAR, *, stage: str = "development", ledger_root: Path | None = None) -> pd.DataFrame:
    """All columns exactly as published (codes such as -9 are NOT converted). A copy, safe to modify.

    Years other than 2019 are final-test data: they need ``stage='final'`` and a ``protocol_registered_v4`` ledger entry.
    """
    _guard_year(year, stage, ledger_root)
    if not available(year):
        raise FileNotFoundError(
            f"NHAMCS {year} files not found under {data_dir()}; see src/opd/data/nhamcs.py for what is needed")
    return _load_raw_cached(year).copy()


def _known(series: pd.Series) -> pd.Series:
    """Missing-value codes (-9 blank, -8 unknown, -7 not applicable) become NaN."""
    return series.where(~series.isin(UNKNOWN_CODES))


def load_visits(valid_wait_only: bool = True, year: int = BASE_YEAR, *, stage: str = "development",
                ledger_root: Path | None = None) -> pd.DataFrame:
    """One row per ED visit with the columns a wait-time model can use, in plain names.

    Only information available when the patient arrives or is triaged is kept as an input. Columns describing what
    happened during or after the visit (length of stay, diagnoses, procedures, disposition, medications, most vital
    signs timing) are deliberately NOT included: they would leak the outcome.

    Columns: record_id, hospital, hospital_key, region, metro, month, weekday (1=Sunday..7=Saturday), arrival_hour,
    arrival_minute_of_day, age, sex (1 female, 2 male), ambulance (1 yes, 2 no, NaN unknown), triage (1-5, 0 none
    reported, 7 no nursing triage, NaN blank or unknown), injury (0 no, 1 yes, 2 questionable, NaN blank; checked against
    the data, and note it is partly derived from diagnosis coding, so it is not a pure arrival-time input), weight
    (PATWT), wait_min.

    ``hospital_key`` is '<year>:<HOSPCODE>' (codes are reassigned every year, so never compare raw codes across years).
    For 2019 ``hospital`` stays the plain integer code (so earlier results reproduce); for other years it equals
    ``hospital_key``. Years other than 2019 are final-test data: ``stage='final'`` and a logged V4 protocol are required.
    """
    raw = load_raw(year, stage=stage, ledger_root=ledger_root)
    arrival = pd.to_numeric(raw["ARRTIME"], errors="coerce")
    key = f"{year}:" + raw["HOSPCODE"].astype("Int64").astype(str)
    out = pd.DataFrame({
        "record_id": [f"N{i:06d}" for i in range(1, len(raw) + 1)],
        "hospital": raw["HOSPCODE"].astype("Int64") if year == BASE_YEAR else key,
        "hospital_key": key,
        "region": raw["REGION"], "metro": raw["MSA"],
        "month": raw["VMONTH"], "weekday": raw["VDAYR"],
        "arrival_hour": (arrival // 100), "arrival_minute_of_day": (arrival // 100) * 60 + (arrival % 100),
        "age": _known(raw["AGE"]), "sex": _known(raw["SEX"]), "ambulance": _known(raw["ARREMS"]),
        "triage": _known(raw["IMMEDR"]), "injury": _known(raw["INJURY"]), "weight": raw["PATWT"],
        TARGET: raw["WAITTIME"],
    })
    if valid_wait_only:
        out = out[out[TARGET] >= 0]                 # drops -9 (blank) and -7 (never seen by a provider)
    else:
        out[TARGET] = _known(out[TARGET])
    return out.reset_index(drop=True)


def describe_target(frame: pd.DataFrame) -> dict:
    wait = frame[TARGET]
    return {"n": int(len(wait)), "mean": float(wait.mean()), "median": float(wait.median()), "sd": float(wait.std()),
            "p90": float(wait.quantile(0.9)), "p99": float(wait.quantile(0.99)), "max": float(wait.max()),
            "skew": float(wait.skew()), "share_zero": float((wait == 0).mean())}


__all__ = ["MappingError", "TARGET", "available", "data_dir", "describe_target", "labels", "layout", "load_raw",
           "load_visits", "np", "parse_dictionary", "paths", "verify_mapping"]
