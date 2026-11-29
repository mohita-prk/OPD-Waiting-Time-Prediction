"""The REAL NHAMCS 2019 emergency-department visits, put into OUR eight-input schema.

What is real and what is not (every column is labelled in ``column_provenance``):

* REAL (US emergency departments): ``arrival_hour``, ``wait_min`` and the extra covariates (region, metro, month,
  weekday, triage, ambulance, age, sex, injury).
* DERIVED proxies (SYNTHETIC in the sense that they are our own labels, not hospital data): ``department`` (from
  age and the injury flag) and ``wing`` (an ARBITRARY relabelling of the four US census regions).
* SYNTHETIC: ``patients_ahead``, ``doctors_on_duty``, ``avg_consult_min``, ``lab_tests_pending``, ``distance_km``.
  NHAMCS records none of them; they are drawn here so that the project's pipeline can run on real waits.

THE LEAKAGE RULE. The generated columns are exactly the missing signal. If they were built from the wait, a model
would only re-learn the generator (a public project did this and reports R2 0.9985). So:

1. ``generate_synthetic_columns`` has no parameter for the target and REFUSES any frame that holds a column outside
   ``ALLOWED_INPUTS`` (the wait, or anything derived from it, cannot be passed in by accident).
2. Its only randomness is a seeded generator that is independent of the data. A hospital's "busy-ness" is the
   first draw of ``default_rng([seed, hospital_id, stream])``: a function of the id number alone.
3. Tests shuffle the wait across rows and require the generated columns to stay bit-identical.

Use terms (CDC readme2019.txt): statistical reporting and analysis only; no attempt to identify patients or
hospitals; no linking with identifiable data. The file is a multistage SAMPLE, not a hospital's queue.
Nothing here describes an Indian outpatient clinic.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

from opd.data.schema import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    TARGET,
)
from opd.data.validation import Issue, validate_frame

SOURCE = "nhamcs2019_real_with_synthetic_columns"
GENERATOR_SEED = 20261128

SYNTHETIC_COLUMNS: tuple[str, ...] = ("patients_ahead", "doctors_on_duty", "avg_consult_min",
                                      "lab_tests_pending", "distance_km")
PROXY_COLUMNS: tuple[str, ...] = ("department", "wing")
REAL_COVARIATES: tuple[str, ...] = ("region", "metro", "month", "weekday", "triage", "ambulance", "age", "sex",
                                    "injury")
OUTPUT_COLUMNS: tuple[str, ...] = ("record_id", "hospital", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET, "source",
                                   *REAL_COVARIATES, "weight")

# The ONLY columns the generator may read. The wait is not here, and neither is anything derived from it
# (hospital mean wait, length of visit, boarding time, quantiles of wait, survey weight).
ALLOWED_INPUTS: tuple[str, ...] = ("hospital", "arrival_hour", "weekday", "month", "region", "metro", "triage", "age",
                                   "injury", "ambulance")

# Same marginal ranges as config/synth.yaml (doctors 1-10, consult 4-20, lab 0-40, distance 0.5-40, patients 0-80).
DEFAULT_RANGES: dict[str, tuple[float, float]] = {
    "patients_ahead": (0, 80), "doctors_on_duty": (1, 10), "avg_consult_min": (4.0, 20.0),
    "lab_tests_pending": (0, 40), "distance_km": (0.5, 40.0),
}

# Weights of the latent score behind each column (before the normal CDF maps it onto the range). Every term is
# a real covariate, a hospital-level random draw that never sees the data, or fresh noise.
COEFFICIENTS: dict[str, dict[str, float]] = {
    "patients_ahead": {"hospital_busyness": 0.50, "hour_wave": 0.35, "weekday": 0.30, "metro": 0.25, "winter": 0.15,
                       "noise": 0.80},
    "doctors_on_duty": {"hospital_size": 0.80, "hour_wave": 0.25, "noise": 0.55},
    "avg_consult_min": {"acuity": 0.40, "age": 0.30, "hospital_pace": 0.30, "noise": 0.80},
    "lab_tests_pending": {"acuity": 0.50, "ambulance": 0.35, "age": 0.30, "hospital_busyness": 0.25, "noise": 0.70},
    "distance_km": {"rural": 0.60, "hospital_catchment": 0.30, "noise": 0.75},
}
HOSPITAL_STREAMS = {"hospital_busyness": 0, "hospital_size": 1, "hospital_pace": 2, "hospital_catchment": 3}
NOISE_STREAM = 99
ACUITY = {1.0: 1.0, 2.0: 0.7, 3.0: 0.2, 4.0: -0.2, 5.0: -0.4}      # triage level 1 = most urgent
WEEKDAY_LOAD = {1: 0.25, 2: 0.5, 7: 0.15}                          # 1 = Sunday ... 7 = Saturday; Monday busiest

# ARBITRARY relabelling of the four US census regions (1 Northeast, 2 Midwest, 3 South, 4 West) into our three
# wings. There is no hospital wing in NHAMCS; this only gives the model a three-level category tied to a real column.
REGION_TO_WING = {1: "Old Wing", 2: "New Wing", 3: "Annexe", 4: "Old Wing"}
ADULT_AGE = 18
NEUTRAL_VALUES = {"patients_ahead": 40, "doctors_on_duty": 5, "avg_consult_min": 12.0, "lab_tests_pending": 20,
                  "distance_km": 20.0}          # constants used where a model must run "without" the synthetic columns


# ---------------------------------------------------------------------------------------------------------------
# derived proxies
# ---------------------------------------------------------------------------------------------------------------
def department_proxy(age: pd.Series, injury: pd.Series) -> pd.Series:
    """Paediatrics if age < 18; Orthopaedics if injury == 1 and age >= 18; otherwise General.

    A missing age counts as an adult; a missing or "questionable" (2) injury flag counts as no injury. This is
    a PROXY label made from two real columns, not a hospital department.
    """
    child = pd.to_numeric(age, errors="coerce") < ADULT_AGE
    injured = pd.to_numeric(injury, errors="coerce") == 1
    out = np.where(child, "Paediatrics", np.where(injured, "Orthopaedics", "General"))
    return pd.Series(out, index=age.index, name="department")


def wing_proxy(region: pd.Series) -> pd.Series:
    """The arbitrary region -> wing relabelling (see ``REGION_TO_WING``). Unknown region codes raise."""
    unknown = ~region.isin(list(REGION_TO_WING))
    if unknown.any():
        raise ValueError(f"unknown region codes: {sorted(map(str, region[unknown].unique()))[:5]}")
    return region.map(REGION_TO_WING).rename("wing")


# ---------------------------------------------------------------------------------------------------------------
# the generator (no target in, no target-derived value in)
# ---------------------------------------------------------------------------------------------------------------
def hospital_draw(hospital: pd.Series | np.ndarray, seed: int, stream: int) -> np.ndarray:
    """One standard-normal draw per hospital id, from ``default_rng([seed, hospital_id, stream])``.

    It is a function of the id number, the seed and the stream and of nothing else: independent of the data and of
    which other hospitals are in the frame.
    """
    ids = pd.Series(np.asarray(hospital))
    if ids.isna().any() or (ids < 0).any():
        raise ValueError("hospital ids must be present and non-negative")
    draws = {int(h): float(np.random.default_rng([int(seed), int(h), int(stream)]).standard_normal())
             for h in ids.unique()}
    return ids.map(lambda h: draws[int(h)]).to_numpy(dtype=float)


def _check_inputs(covariates: pd.DataFrame) -> None:
    extra = [c for c in covariates.columns if c not in ALLOWED_INPUTS]
    if extra:
        raise ValueError(f"the generator refuses columns it is not allowed to read: {extra} "
                         f"(allowed: {list(ALLOWED_INPUTS)}); the wait must never be passed in")
    missing = [c for c in ALLOWED_INPUTS if c not in covariates.columns]
    if missing:
        raise ValueError(f"missing generator inputs: {missing}")


def _components(cov: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    hour = cov["arrival_hour"].to_numpy(dtype=float)
    month = pd.to_numeric(cov["month"], errors="coerce").to_numpy(dtype=float)
    age = pd.to_numeric(cov["age"], errors="coerce").to_numpy(dtype=float)
    triage = pd.to_numeric(cov["triage"], errors="coerce")
    parts = {name: hospital_draw(cov["hospital"], seed, stream) for name, stream in HOSPITAL_STREAMS.items()}
    parts["hour_wave"] = np.sqrt(2.0) * np.cos(2 * np.pi * (hour - 14.0) / 24.0)         # peaks mid-afternoon
    parts["weekday"] = pd.to_numeric(cov["weekday"], errors="coerce").map(WEEKDAY_LOAD).fillna(0.0).to_numpy() * 2 - 0.4
    parts["metro"] = np.where(pd.to_numeric(cov["metro"], errors="coerce") == 1, 0.5, -0.5)
    parts["rural"] = -parts["metro"]
    parts["winter"] = np.where(np.isin(month, (12, 1, 2, 3)), 0.5, -0.5)
    parts["acuity"] = triage.map(ACUITY).fillna(0.0).to_numpy()
    parts["age"] = np.nan_to_num(np.clip((age - 38.0) / 25.0, -2.0, 2.0), nan=0.0)
    parts["ambulance"] = np.where(pd.to_numeric(cov["ambulance"], errors="coerce") == 1, 0.8, -0.1)
    return parts


def generate_synthetic_columns(covariates: pd.DataFrame, seed: int = GENERATOR_SEED,
                               ranges: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """The five SYNTHETIC columns for the given visits. The signature has no target and none can be passed.

    ``covariates`` must hold exactly the columns in ``ALLOWED_INPUTS``. Each column is a latent score (weights in
    ``COEFFICIENTS``: real covariates, a per-hospital random draw, noise) pushed through the normal CDF onto the
    range of ``config/synth.yaml``. Row noise is drawn in row order, so build from the whole file in its order.
    """
    _check_inputs(covariates)
    ranges = {**DEFAULT_RANGES, **(ranges or {})}
    parts = _components(covariates, seed)
    noise = np.random.default_rng([int(seed), NOISE_STREAM]).standard_normal((len(covariates), len(SYNTHETIC_COLUMNS)))
    out: dict[str, np.ndarray] = {}
    for j, column in enumerate(SYNTHETIC_COLUMNS):
        weights = COEFFICIENTS[column]
        z = noise[:, j] * weights["noise"]
        for name, weight in weights.items():
            if name != "noise":
                z = z + weight * parts[name]
        u = np.clip(ndtr(z / np.sqrt(sum(w * w for w in weights.values()))), 0.0, 1.0)
        low, high = ranges[column]
        if column in ("patients_ahead", "doctors_on_duty", "lab_tests_pending"):
            out[column] = np.minimum(low + np.floor(u * (high - low + 1)), high).astype(np.int64)
        else:
            out[column] = np.clip(np.round(low + u * (high - low), 1), low, high)
    return pd.DataFrame(out, index=covariates.index)[list(SYNTHETIC_COLUMNS)]


def build_in_schema(visits: pd.DataFrame, seed: int = GENERATOR_SEED,
                    ranges: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """Real visits (``opd.data.nhamcs.load_visits``) in our schema. The wait is copied through untouched and is
    NOT given to the generator (``visits[list(ALLOWED_INPUTS)]`` is all it sees)."""
    synthetic = generate_synthetic_columns(visits[list(ALLOWED_INPUTS)], seed, ranges)
    out = pd.DataFrame(index=visits.index)
    out["record_id"] = visits["record_id"]
    out["hospital"] = visits["hospital"]
    out["arrival_hour"] = visits["arrival_hour"].astype(int)
    out = out.join(synthetic)
    out["department"] = department_proxy(visits["age"], visits["injury"])
    out["wing"] = wing_proxy(visits["region"])
    out[TARGET] = visits[TARGET]
    out["source"] = SOURCE
    for column in (*REAL_COVARIATES, "weight"):
        out[column] = visits[column]
    return out[list(OUTPUT_COLUMNS)].reset_index(drop=True)


def column_bytes(values: pd.Series) -> bytes:
    """Exact bytes of a column (numbers as stored, text as UTF-8), for bit-for-bit comparisons."""
    array = values.to_numpy()
    if array.dtype == object:
        return chr(31).join(map(str, array)).encode("utf-8")
    return array.tobytes()


def generator_accepts_target() -> bool:
    """False when the generator's signature mentions the wait (checked by a test and recorded in the results)."""
    names = set(inspect.signature(generate_synthetic_columns).parameters)
    return any("wait" in n or n in ("y", "target", TARGET) for n in names)


# ---------------------------------------------------------------------------------------------------------------
# provenance / metadata
# ---------------------------------------------------------------------------------------------------------------
def column_provenance() -> dict[str, dict[str, str]]:
    """Every column of the in-schema CSV with its kind: REAL, DERIVED_PROXY, SYNTHETIC or IDENTIFIER."""
    rows = {
        "record_id": ("IDENTIFIER", "row label made by this project (N000001...); not a patient identifier"),
        "hospital": ("REAL", "NHAMCS hospital code (HOSPCODE); used only for grouped validation and for the per-hospital random draws"),
        "arrival_hour": ("REAL", "hour of arrival (0-23) from ARRTIME"),
        "department": ("DERIVED_PROXY", "Paediatrics if age < 18; Orthopaedics if injury == 1 and age >= 18; else General. A label made from two real columns, NOT a hospital department"),
        "wing": ("DERIVED_PROXY", "ARBITRARY relabelling of the 4 US regions (Northeast, West -> Old Wing; Midwest -> New Wing; South -> Annexe). NOT a hospital wing"),
        TARGET: ("REAL", "WAITTIME: minutes from arrival to first provider contact"),
        "source": ("IDENTIFIER", f"constant '{SOURCE}'"),
        "weight": ("REAL", "PATWT survey weight (kept for reference; never a model input)"),
    }
    for column, text in (("region", "census region 1-4"), ("metro", "1 metropolitan, 2 not"), ("month", "visit month"),
                         ("weekday", "1 Sunday .. 7 Saturday"), ("triage", "IMMEDR triage level 1-5, 0 none, 7 no triage; blank if unknown"),
                         ("ambulance", "1 arrived by ambulance, 2 not"), ("age", "years"), ("sex", "1 female, 2 male"),
                         ("injury", "0 no, 1 injury/poisoning/adverse effect related, 2 questionable")):
        rows[column] = ("REAL", text)
    for column in SYNTHETIC_COLUMNS:
        rows[column] = ("SYNTHETIC", f"drawn by generate_synthetic_columns, range {DEFAULT_RANGES[column]}, "
                                     f"built from {sorted(k for k in COEFFICIENTS[column] if k != 'noise')} and noise; NOT recorded by NHAMCS")
    meaning = {name: {"kind": kind, "what": what} for name, (kind, what) in rows.items()}
    assert set(meaning) == set(OUTPUT_COLUMNS), set(OUTPUT_COLUMNS) ^ set(meaning)
    return {c: meaning[c] for c in OUTPUT_COLUMNS}


def build_metadata(frame: pd.DataFrame, *, seed: int, csv_sha256: str) -> dict:
    ages, injury = frame["age"], frame["injury"]
    return {
        "name": "NHAMCS 2019 emergency visits in the OPD schema",
        "source_value": SOURCE,
        "rows": int(len(frame)), "hospitals": int(frame["hospital"].nunique()), "csv_sha256": csv_sha256,
        "honesty": ("Waits are REAL (US emergency departments, CDC NHAMCS 2019 sample). Five input columns, "
                    "department and wing are SYNTHETIC or arbitrary proxies. Nothing here describes an Indian "
                    "outpatient clinic and no score on it is the accuracy of a real hospital."),
        "use_terms": ("CDC readme2019.txt: statistical reporting and analysis only; no attempt to identify patients or "
                      "hospitals; no linking with identifiable data. The raw CDC file is kept outside this repository."),
        "columns": column_provenance(),
        "synthetic_columns": list(SYNTHETIC_COLUMNS),
        "proxy_columns": list(PROXY_COLUMNS),
        "generator": {
            "function": "opd.data.nhamcs_schema.generate_synthetic_columns", "seed": int(seed),
            "ranges": {k: list(v) for k, v in DEFAULT_RANGES.items()}, "coefficients": COEFFICIENTS,
            "allowed_inputs": list(ALLOWED_INPUTS), "target_in_signature": generator_accepts_target(),
            "hospital_streams": HOSPITAL_STREAMS,
            "rule": "the generator reads only ALLOWED_INPUTS; no wait, no value derived from the wait",
        },
        "mappings": {
            "department": "Paediatrics if age < 18; Orthopaedics if injury == 1 and age >= 18; otherwise General",
            "wing": {str(k): v for k, v in REGION_TO_WING.items()}, "wing_note": "arbitrary relabelling, not a hospital wing",
        },
        "counts": {
            "department": {k: int(v) for k, v in frame["department"].value_counts().items()},
            "wing": {k: int(v) for k, v in frame["wing"].value_counts().items()},
            "age_missing_treated_as_adult": int(ages.isna().sum()),
            "injury_missing_or_questionable_treated_as_no_injury": int((injury.isna() | (injury == 2)).sum()),
        },
    }


# ---------------------------------------------------------------------------------------------------------------
# validation with a dataset-specific wait range
# ---------------------------------------------------------------------------------------------------------------
def validate_in_schema(frame: pd.DataFrame, wait_range: tuple[float, float] = (0.0, 1440.0)) -> tuple[list[Issue], dict]:
    """``validate_frame`` with the project's wait range swapped for this data set's.

    The project caps waits at 0.5-600 minutes (``HARD_RANGES``, left untouched). Real emergency waits include 0 and
    reach 1440 (a full day), so the default check's wait-range issue is replaced by one against ``wait_range``.
    Returns the remaining issues and a report that keeps the default result for the record.
    """
    default = validate_frame(frame, labelled=True, unique_ids=True)
    wait_issue = [i for i in default if i.column == TARGET and i.rule == "out_of_range"]
    others = [i for i in default if i not in wait_issue]
    wait = pd.to_numeric(frame[TARGET], errors="coerce")
    low, high = wait_range
    own = int(((wait < low) | (wait > high)).sum())
    issues = list(others)
    if own:
        issues.append(Issue(TARGET, "out_of_range", f"outside [{low}, {high}]", own))
    report = {
        "rows": int(len(frame)),
        "default_check_issues": [str(i) for i in default],
        "default_wait_out_of_range_rows": int(sum(i.rows for i in wait_issue)),
        "wait_range_used": [low, high],
        "issues_with_dataset_range": [str(i) for i in issues],
        "waits_above_200": int((wait > 200).sum()), "waits_above_600": int((wait > 600).sum()),
        "waits_equal_0": int((wait == 0).sum()), "waits_below_0_5": int((wait < 0.5).sum()), "wait_max": float(wait.max()),
    }
    return issues, report


# ---------------------------------------------------------------------------------------------------------------
# hospital-block statistics
# ---------------------------------------------------------------------------------------------------------------
def spearman(x: np.ndarray, y: np.ndarray) -> float:
    result = stats.spearmanr(x, y)
    return float(result.statistic)


def spearman_block_bootstrap(x, y, groups, *, reps: int = 2000, seed: int = GENERATOR_SEED) -> dict:
    """Spearman correlation with a 95% interval from resampling whole hospitals (visits of one hospital stay together)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    codes, _ = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes))
    parts = np.split(order, bounds[:-1])
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([parts[h] for h in rng.integers(0, len(parts), len(parts))])
        a, b = stats.rankdata(x[idx]), stats.rankdata(y[idx])
        draws[r] = np.corrcoef(a, b)[0, 1]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"spearman": spearman(x, y), "ci_low": float(low), "ci_high": float(high), "n_rows": int(len(x)),
            "n_hospitals": int(len(parts)), "reps": int(reps)}


def covariate_path(frame: pd.DataFrame, column: str, inputs: pd.DataFrame) -> np.ndarray:
    """Least-squares fit of a synthetic column on the REAL covariates it may be built from (no hospital id, no wait).

    Used to split a correlation with the wait into a part that runs through real covariates and a remainder.
    """
    design = pd.get_dummies(inputs.drop(columns=["hospital"]).astype(float).astype(str), dtype=float)
    design.insert(0, "const", 1.0)
    beta, *_ = np.linalg.lstsq(design.to_numpy(), frame[column].to_numpy(dtype=float), rcond=None)
    return design.to_numpy() @ beta


__all__ = ["ALLOWED_INPUTS", "COEFFICIENTS", "DEFAULT_RANGES", "GENERATOR_SEED", "NEUTRAL_VALUES", "OUTPUT_COLUMNS",
           "RAW_FEATURES", "REGION_TO_WING", "SOURCE", "SYNTHETIC_COLUMNS", "build_in_schema", "build_metadata",
           "column_bytes", "column_provenance", "covariate_path", "department_proxy", "generate_synthetic_columns",
           "generator_accepts_target", "hospital_draw", "spearman", "spearman_block_bootstrap", "validate_in_schema",
           "wing_proxy"]
