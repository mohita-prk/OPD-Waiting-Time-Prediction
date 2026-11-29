"""Real NHAMCS 2019 emergency waits in OUR schema: build the data, check the pipeline pieces, run a control experiment.

    python -m opd.cli.nhamcs_in_schema [--steps data,leakage,validate,clean,e2e,control] [--model-dir DIR]

Everything here is REAL US emergency-department waits plus FIVE SYNTHETIC input columns and two proxy columns
(department, wing). It never describes an Indian outpatient clinic and no number is the accuracy of a real hospital.

Steps (each writes one JSON file in ``results/nhamcs/in_schema``; the README is rendered from those JSON files only):

    data      CSV + metadata in ``data/nhamcs_in_schema``
    leakage   the generator has no target input; shuffling the wait leaves the generated columns bit-identical;
              Spearman correlation of each synthetic column with the wait (hospital-block bootstrap) and what chance gives
    validate  ``validate_frame`` with the project's 600-minute wait cap versus this data set's range
    clean     what the target-typo rule (wait > 200 divided by 10) would do to real waits; cleaning WITHOUT it
    e2e       fit the project's HybridModel, write a model directory, serve 5 real rows through ``ServingPipeline``
    control   hospital-grouped CV: real-only vs real+synthetic columns for ridge, HGB and the hybrid vs the median
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from opd.config import load_config, project_root
from opd.data import nhamcs
from opd.data import nhamcs_schema as ns
from opd.data.cleaning import clean
from opd.data.schema import NUMERIC_FEATURES, RAW_FEATURES, TARGET
from opd.evaluation.significance import verdict as verdict_rule
from opd.features.engineering import build_features
from opd.models.glm_fallback import GammaGLMFallback
from opd.models.hybrid import HybridModel
from opd.registry import manifest as manifest_io
from opd.serving.pipeline import ServingPipeline
from opd.serving.store import Store

QUANTILES = (0.1, 0.5, 0.9)
QCOLS = ("p10", "p50", "p90")
LABEL = "REAL US emergency-department waits; five input columns, department and wing are SYNTHETIC/proxy"
CSV_NAME, META_NAME = "nhamcs_in_schema.csv", "metadata.json"
PREREG_RE = re.compile(r"<!-- PREREG:BEGIN -->(.*?)<!-- PREREG:END -->", re.S)


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------
def load_settings(path: Path | None = None) -> dict:
    path = path or project_root() / "config" / "nhamcs_in_schema.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"not JSON serialisable: {type(value)}")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_default, allow_nan=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _py(value):
    return value.item() if hasattr(value, "item") else value


# ---------------------------------------------------------------------------------------------------------------
# step: data
# ---------------------------------------------------------------------------------------------------------------
def step_data(visits: pd.DataFrame, settings: dict, out_dir: Path) -> pd.DataFrame:
    seed = settings["generator"]["seed"]
    frame = ns.build_in_schema(visits, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / CSV_NAME
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    write_json(out_dir / META_NAME, ns.build_metadata(frame, seed=seed, csv_sha256=sha256_file(csv_path)))
    return frame


# ---------------------------------------------------------------------------------------------------------------
# step: leakage
# ---------------------------------------------------------------------------------------------------------------
def permutation_test(visits: pd.DataFrame, seed: int, shuffles: int = 3) -> dict:
    """Shuffle the wait across rows and rebuild: the generated columns (and proxies) must not move at all."""
    base = ns.build_in_schema(visits, seed)
    watched = [*ns.SYNTHETIC_COLUMNS, *ns.PROXY_COLUMNS, "arrival_hour"]
    rng = np.random.default_rng(seed + 7)
    identical = []
    for _ in range(shuffles):
        shuffled = visits.copy()
        shuffled[TARGET] = rng.permutation(shuffled[TARGET].to_numpy())
        again = ns.build_in_schema(shuffled, seed)
        same = all(ns.column_bytes(base[c]) == ns.column_bytes(again[c]) for c in watched)
        moved = float((again[TARGET].to_numpy() != base[TARGET].to_numpy()).mean())
        identical.append({"bit_identical": bool(same), "share_of_waits_moved": moved})
    return {"shuffles": shuffles, "all_bit_identical": all(r["bit_identical"] for r in identical), "runs": identical}


def rejects_wait_column(visits: pd.DataFrame) -> bool:
    try:
        ns.generate_synthetic_columns(visits[list(ns.ALLOWED_INPUTS)].assign(**{TARGET: visits[TARGET]}))
    except ValueError:
        return True
    return False


def step_leakage(visits: pd.DataFrame, frame: pd.DataFrame, settings: dict) -> dict:
    cfg, seed = settings["leakage"], settings["generator"]["seed"]
    wait = frame[TARGET].to_numpy(dtype=float)
    groups = frame["hospital"].to_numpy()
    wait_rank = stats.rankdata(wait)
    covariates = visits[list(ns.ALLOWED_INPUTS)]
    reference = ns.spearman_block_bootstrap(frame["arrival_hour"], wait, groups, reps=cfg["spearman_reps"], seed=cfg["seed"])
    null_rows = []
    for offset in range(1, cfg["null_seeds"] + 1):
        other = ns.generate_synthetic_columns(covariates, seed + offset)
        null_rows.append([np.corrcoef(stats.rankdata(other[c].to_numpy()), wait_rank)[0, 1] for c in ns.SYNTHETIC_COLUMNS])
    null = np.array(null_rows)
    columns = {}
    for j, column in enumerate(ns.SYNTHETIC_COLUMNS):
        result = ns.spearman_block_bootstrap(frame[column], wait, groups, reps=cfg["spearman_reps"], seed=cfg["seed"])
        fitted = ns.covariate_path(frame, column, covariates)
        remainder = frame[column].to_numpy(dtype=float) - fitted
        low, high = np.percentile(null[:, j], [2.5, 97.5])
        result.update({
            "built_from": sorted(k for k in ns.COEFFICIENTS[column] if k != "noise"),
            "via_real_covariates_spearman": ns.spearman(fitted, wait),
            "remainder_spearman": ns.spearman(remainder, wait),
            "ci_includes_zero": bool(result["ci_low"] <= 0 <= result["ci_high"]),
            "other_seeds": {"n_seeds": int(len(null)), "mean": float(null[:, j].mean()), "sd": float(null[:, j].std(ddof=1)),
                            "p2_5": float(low), "p97_5": float(high),
                            "this_seed_inside": bool(low <= result["spearman"] <= high)},
        })
        columns[column] = result
    return {
        "label": LABEL, "generator_seed": seed,
        "guarantees": {
            "target_in_signature": ns.generator_accepts_target(),
            "rejects_a_frame_with_the_wait_column": rejects_wait_column(visits),
            "allowed_inputs": list(ns.ALLOWED_INPUTS),
            "permutation_test": permutation_test(visits, seed),
        },
        "spearman_with_wait": columns,
        "reference_real_column": {"arrival_hour": reference},
        "reading": ("A correlation of a synthetic column with the wait can only come from (1) the real covariates it is built from "
                    "('via_real_covariates_spearman': the fit of the column on those covariates, no hospital id, no wait), or "
                    "(2) chance in the per-hospital random draws ('other_seeds': regenerating with other seeds shows how large "
                    "that chance part is). The wait is never an input."),
    }


# ---------------------------------------------------------------------------------------------------------------
# steps: validation and cleaning
# ---------------------------------------------------------------------------------------------------------------
def step_validate(frame: pd.DataFrame, settings: dict) -> dict:
    low, high = settings["validation"]["wait_range"]
    issues, report = ns.validate_in_schema(frame, (low, high))
    report["label"] = LABEL
    report["valid_with_dataset_range"] = not issues
    report["handling"] = ("src/opd/data/schema.py is unchanged (HARD_RANGES wait = 0.5-600). This data set uses its own wait range "
                          f"[{low}, {high}] through opd.data.nhamcs_schema.validate_in_schema; zero-minute waits are real and kept.")
    return report


def step_clean(frame: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, dict]:
    cfg = load_config()
    threshold = cfg["cleaning"]["target_typo_threshold"]
    with_rule, rep_on = clean(frame, cfg, labelled=True)
    without_rule, rep_off = clean(frame, cfg, labelled=settings["cleaning"]["labelled"])
    aligned = with_rule.set_index("record_id")[TARGET].reindex(frame["record_id"]).to_numpy()
    changed = ~np.isclose(aligned, frame[TARGET].to_numpy(dtype=float))
    original = frame[TARGET].to_numpy(dtype=float)
    top = frame.loc[changed].nlargest(5, TARGET)
    report = {
        "label": LABEL, "typo_rule": {"threshold_min": threshold, "divisor": cfg["cleaning"]["target_typo_divisor"]},
        "rows": int(len(frame)),
        "waits_the_typo_rule_would_wrongly_change": int(changed.sum()),
        "share_of_rows": float(changed.mean()),
        "all_changed_rows_are_real_waits_above_threshold": bool((original[changed] > threshold).all()),
        "wait_summary_original": _summary(original),
        "wait_summary_after_typo_rule": _summary(aligned),
        "largest_examples": [{"record_id": r.record_id, "original": float(getattr(r, TARGET)),
                              "after_rule": float(getattr(r, TARGET)) / cfg["cleaning"]["target_typo_divisor"]} for r in top.itertuples()],
        "steps_with_typo_rule": rep_on.as_dict(), "steps_used_labelled_false": rep_off.as_dict(),
        "used": "labelled=False (no target-typo rule)",
        "wait_unchanged_when_labelled_false": bool(np.array_equal(without_rule[TARGET].to_numpy(), original)),
        "rows_unchanged_when_labelled_false": int(len(without_rule)) == int(len(frame)),
    }
    return without_rule, report


def _summary(values: np.ndarray) -> dict:
    return {"mean": float(np.mean(values)), "median": float(np.median(values)), "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values))}


# ---------------------------------------------------------------------------------------------------------------
# step: end to end through the serving pipeline
# ---------------------------------------------------------------------------------------------------------------
def split_hospitals(hospitals: pd.Series, fractions: dict, seed: int) -> dict[str, np.ndarray]:
    ids = np.sort(hospitals.unique())
    shuffled = np.random.default_rng(seed).permutation(ids)
    n = len(shuffled)
    n_train = max(1, int(round(fractions["train"] * n)))
    n_cal = max(1, int(round(fractions["calibration"] * n)))
    return {"train": shuffled[:n_train], "calibration": shuffled[n_train:n_train + n_cal], "test": shuffled[n_train + n_cal:]}


def step_end_to_end(frame: pd.DataFrame, settings: dict, workdir: Path, *, csv_sha256: str = "0" * 8) -> dict:
    cfg, e2e = load_config(), settings["end_to_end"]
    parts = split_hospitals(frame["hospital"], e2e["hospital_split"], e2e["seed"])
    train, held, test = (frame[frame["hospital"].isin(parts[k])] for k in ("train", "calibration", "test"))
    kwargs = {"baseline_kind": cfg["baseline"]["kind"], "default_consult_min": cfg["features"]["default_avg_consult_min"]}
    x_train = build_features(train, **kwargs)
    model = HybridModel(cfg["model"]["hgb"], use_calendar=False, seed=cfg["model"]["random_state"]).fit(x_train, train[TARGET])
    fallback = GammaGLMFallback(**cfg["model"]["glm"]).fit(x_train, train[TARGET])
    quantiles = model.predict_quantiles(build_features(held, **kwargs))
    directory = workdir / "model"
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record_id": held["record_id"].to_numpy(), "wing": held["wing"].to_numpy(), "actual": held[TARGET].to_numpy(),
                  **quantiles.to_dict("list")}).to_csv(directory / "calibration_set.csv", index=False)
    test_q = model.predict_quantiles(build_features(test, **kwargs))
    median_q = float(np.median(train[TARGET]))
    metrics = {"mae_p50_test_hospitals": float(np.mean(np.abs(test_q["p50"] - test[TARGET]))),
               "mae_train_median_test_hospitals": float(np.mean(np.abs(test[TARGET] - median_q)))}
    manifest = manifest_io.write_model_dir(
        directory, model, kind="hybrid", version=e2e["version"], data_sha256=csv_sha256[:8], metrics=metrics,
        ranges=manifest_io.feature_ranges(train, list(NUMERIC_FEATURES)), calibration="calibration_set.csv", fallback_model=fallback,
        config={"data": ns.SOURCE, "note": "trained on real NHAMCS waits with SYNTHETIC input columns; not for any real hospital"})

    picks = test.sample(n=min(e2e["n_requests"], len(test)), random_state=e2e["seed"])
    store = Store(f"sqlite:///{(workdir / 'e2e.db').as_posix()}")
    responses = []
    try:
        pipeline = ServingPipeline(cfg, store, directory)
        pipeline.load()
        for row in picks.itertuples(index=False):
            request = {name: _py(getattr(row, name)) for name in RAW_FEATURES}
            request["visit_date"] = None
            answer = pipeline.predict(request, uuid.uuid4().hex[:12])
            responses.append({"record_id": row.record_id, "actual_wait_min": float(getattr(row, TARGET)),
                              "request": {k: v for k, v in request.items() if k != "visit_date"},
                              "estimate": answer["estimate"], "range": answer["range"], "median": answer["median"],
                              "model_kind": answer["model_kind"], "status": answer["status"], "warnings": answer["warnings"],
                              "drivers": answer["drivers"]})
        ready, pstatus, counts = pipeline.ready, pipeline.status, store.counts()
    finally:
        store.engine.dispose()
    return {"label": LABEL, "hospitals": {k: int(len(v)) for k, v in parts.items()},
            "rows": {"train": int(len(train)), "calibration": int(len(held)), "test": int(len(test))},
            "model": {"kind": manifest.kind, "version": manifest.version, "artifact_sha256": manifest.artifact_sha256,
                      "files": sorted(p.name for p in directory.iterdir()), "use_calendar": False,
                      "fallback": manifest.fallback, "metrics": manifest.metrics},
            "pipeline": {"ready": ready, "status": pstatus, "predictions_logged": counts["predictions"]},
            "requests": responses,
            "reading": ("The wiring works end to end on real waits. The five rows are a demonstration, not an evaluation: the "
                        "model sees synthetic inputs, so these numbers say nothing about a real hospital.")}


# ---------------------------------------------------------------------------------------------------------------
# step: control experiment
# ---------------------------------------------------------------------------------------------------------------
class HospitalBootstrap:
    """Bootstrap that resamples whole hospitals (visits of one hospital stay together). Same draws for every comparison."""

    def __init__(self, groups, reps: int, seed: int):
        self.codes, uniques = pd.factorize(np.asarray(groups))
        self.n_groups = len(uniques)
        self.counts = np.bincount(self.codes, minlength=self.n_groups).astype(float)
        self.index = np.random.default_rng(seed).integers(0, self.n_groups, size=(reps, self.n_groups))
        self.denominator = self.counts[self.index].sum(axis=1)
        self.reps = reps

    def means(self, values: np.ndarray) -> np.ndarray:
        sums = np.bincount(self.codes, weights=np.asarray(values, dtype=float), minlength=self.n_groups)
        return sums[self.index].sum(axis=1) / self.denominator

    def mean_ci(self, values: np.ndarray) -> dict:
        low, high = np.percentile(self.means(values), [2.5, 97.5])
        return {"value": float(np.mean(values)), "ci_low": float(low), "ci_high": float(high)}

    def compare(self, loss_a: np.ndarray, loss_b: np.ndarray, min_improvement: float) -> dict:
        """A versus B on identical rows: ``delta`` = mean(loss_A - loss_B), negative means A is better (protocol 2.3)."""
        diff = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
        low, high = np.percentile(self.means(diff), [2.5, 97.5])
        mean_a, mean_b = float(np.mean(loss_a)), float(np.mean(loss_b))
        relative = (mean_b - mean_a) / mean_b if mean_b else 0.0
        return {"loss_a": mean_a, "loss_b": mean_b, "delta": float(diff.mean()), "ci_low": float(low), "ci_high": float(high),
                "ci_half_width": float((high - low) / 2), "relative_improvement": float(relative),
                "verdict": verdict_rule(float(low), float(high), float(relative), min_improvement)}


def _tabular(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    parts = []
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return ColumnTransformer(parts)


def _as_text(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame[columns].copy()
    for column in columns:
        out[column] = out[column].astype(object).where(out[column].notna(), "unknown").astype(str)
    return out


def _tabular_inputs(frame: pd.DataFrame, control: dict, with_synthetic: bool) -> tuple[pd.DataFrame, list[str], list[str]]:
    numeric = list(control["real_numeric"]) + (list(ns.SYNTHETIC_COLUMNS) if with_synthetic else [])
    categorical = list(control["real_categorical"])
    data = pd.concat([frame[numeric].astype(float).reset_index(drop=True), _as_text(frame, categorical).reset_index(drop=True)], axis=1)
    return data, numeric, categorical


def _ordered(raw: np.ndarray, index) -> pd.DataFrame:
    return pd.DataFrame(np.sort(np.clip(raw, 0.0, None), axis=1), columns=list(QCOLS), index=index)


def predict_median(train: pd.DataFrame, test: pd.DataFrame, **_) -> pd.DataFrame:
    row = np.quantile(train[TARGET].to_numpy(dtype=float), QUANTILES)
    return _ordered(np.tile(row, (len(test), 1)), test.index)


def predict_ridge(train: pd.DataFrame, test: pd.DataFrame, *, control: dict, with_synthetic: bool, **_) -> pd.DataFrame:
    """Ridge on log(1+wait); the quantiles add the training residual quantiles back (as the project's GLM fallback does)."""
    x_train, numeric, categorical = _tabular_inputs(train, control, with_synthetic)
    x_test, *_ = _tabular_inputs(test, control, with_synthetic)
    y = np.log1p(train[TARGET].to_numpy(dtype=float))
    pipe = Pipeline([("design", _tabular(numeric, categorical)), ("ridge", Ridge(alpha=control["ridge_alpha"]))]).fit(x_train, y)
    residual_q = np.quantile(y - pipe.predict(x_train), QUANTILES)
    return _ordered(np.expm1(pipe.predict(x_test)[:, None] + residual_q[None, :]), test.index)


def predict_hgb(train: pd.DataFrame, test: pd.DataFrame, *, control: dict, with_synthetic: bool, hgb: dict, seed: int, **_) -> pd.DataFrame:
    """Three quantile-loss HistGradientBoosting heads (same settings as the project's hybrid residual heads)."""
    x_train, numeric, categorical = _tabular_inputs(train, control, with_synthetic)
    x_test, *_ = _tabular_inputs(test, control, with_synthetic)
    design = _tabular(numeric, categorical).fit(x_train)
    a_train, a_test = design.transform(x_train), design.transform(x_test)
    y = train[TARGET].to_numpy(dtype=float)
    raw = np.column_stack([
        HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=hgb["max_iter"], learning_rate=hgb["learning_rate"],
                                      max_leaf_nodes=hgb["max_leaf_nodes"], min_samples_leaf=hgb["min_samples_leaf"],
                                      l2_regularization=hgb["l2_regularization"], random_state=seed).fit(a_train, y).predict(a_test)
        for q in QUANTILES])
    return _ordered(raw, test.index)


def _schema_inputs(frame: pd.DataFrame, with_synthetic: bool) -> pd.DataFrame:
    out = frame[list(RAW_FEATURES)].copy()
    if not with_synthetic:                       # constants carry no information: the hybrid then sees only the real/proxy columns
        for column, value in ns.NEUTRAL_VALUES.items():
            out[column] = float(value)
    return out


def predict_hybrid(train: pd.DataFrame, test: pd.DataFrame, *, with_synthetic: bool, hgb: dict, seed: int, base: dict, **_) -> pd.DataFrame:
    """The project's HybridModel (linear baseline + quantile boosting). It can only read the 8 schema inputs; without the
    synthetic columns they are set to constants."""
    model = HybridModel(hgb, use_calendar=False, seed=seed).fit(build_features(_schema_inputs(train, with_synthetic), **base), train[TARGET])
    return model.predict_quantiles(build_features(_schema_inputs(test, with_synthetic), **base))


MODELS = {"ridge": predict_ridge, "hgb": predict_hgb, "hybrid": predict_hybrid}


def row_losses(actual: np.ndarray, quantiles: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-row absolute error of the median and per-row mean pinball loss over p10, p50, p90."""
    pins = []
    for q, column in zip(QUANTILES, QCOLS, strict=True):
        diff = actual - quantiles[column].to_numpy(dtype=float)
        pins.append(np.maximum(q * diff, (q - 1.0) * diff))
    return {"mae": np.abs(actual - quantiles["p50"].to_numpy(dtype=float)), "pinball": np.mean(pins, axis=0)}


def prereg_record(settings: dict, root: Path | None = None) -> dict:
    path = (root or project_root()) / settings["paths"]["preregistration"]
    if not path.is_file():
        return {"found": False}
    match = PREREG_RE.search(path.read_text(encoding="utf-8"))
    if not match:
        return {"found": False}
    text = match.group(1).strip()
    return {"found": True, "file": settings["paths"]["preregistration"], "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text": text}


def step_control(frame: pd.DataFrame, settings: dict, *, prereg: dict | None = None, quiet: bool = False) -> dict:
    control, cfg = settings["control"], load_config()
    frame = frame.reset_index(drop=True)
    actual = frame[TARGET].to_numpy(dtype=float)
    groups = frame["hospital"].to_numpy().astype(int)
    hgb, seed_model = cfg["model"]["hgb"], cfg["model"]["random_state"]
    base = {"baseline_kind": cfg["baseline"]["kind"], "default_consult_min": cfg["features"]["default_avg_consult_min"]}
    splitter = GroupKFold(n_splits=control["n_splits"], shuffle=True, random_state=control["seed"])
    folds = list(splitter.split(frame, actual, groups))
    variants = {"median|baseline": (predict_median, False)}
    for name, fn in MODELS.items():
        variants[f"{name}|real_only"] = (fn, False)
        variants[f"{name}|real_plus_synthetic"] = (fn, True)
    oof = {key: pd.DataFrame(np.nan, index=frame.index, columns=list(QCOLS)) for key in variants}
    for number, (train_idx, test_idx) in enumerate(folds, start=1):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        for key, (fn, with_synthetic) in variants.items():
            started = time.perf_counter()
            oof[key].iloc[test_idx] = fn(train, test, control=control, with_synthetic=with_synthetic, hgb=hgb, seed=seed_model,
                                         base=base).to_numpy()
            if not quiet:
                print(f"  fold {number}/{len(folds)} {key:<28s} {time.perf_counter() - started:5.1f}s", flush=True)
    boot = HospitalBootstrap(groups, control["bootstrap_reps"], control["bootstrap_seed"])
    min_improvement = cfg["gates"]["min_mae_improvement"]
    losses = {key: row_losses(actual, q) for key, q in oof.items()}
    scores = {}
    for key, q in oof.items():
        inside = ((actual >= q["p10"].to_numpy()) & (actual <= q["p90"].to_numpy())).astype(float)
        scores[key] = {"mae": boot.mean_ci(losses[key]["mae"]), "pinball": boot.mean_ci(losses[key]["pinball"]),
                       "coverage_80": boot.mean_ci(inside), "mean_width_min": float((q["p90"] - q["p10"]).mean())}
    synth_effect = {name: {metric: boot.compare(losses[f"{name}|real_plus_synthetic"][metric], losses[f"{name}|real_only"][metric], min_improvement)
                           for metric in ("mae", "pinball")} for name in MODELS}
    vs_median = {key: {metric: boot.compare(losses[key][metric], losses["median|baseline"][metric], min_improvement)
                       for metric in ("mae", "pinball")} for key in variants if key != "median|baseline"}
    return {
        "label": LABEL, "status": "CONTROL experiment, not a final test; nothing here is the accuracy of a real hospital",
        "design": {"rows": int(len(frame)), "hospitals": int(len(np.unique(groups))), "folds": control["n_splits"], "fold_seed": control["seed"],
                   "folds_detail": [{"rows": int(len(t)), "hospitals": int(len(np.unique(groups[t])))} for _, t in folds],
                   "bootstrap": {"unit": "hospital (whole hospitals resampled)", "reps": control["bootstrap_reps"], "seed": control["bootstrap_seed"]},
                   "verdict_rule": "docs/EVALUATION_PROTOCOL.md 2.3: BETTER if CI upper < 0 and relative improvement >= "
                                   f"{min_improvement:.0%}; WORSE if CI lower > 0; otherwise NO DETECTABLE DIFFERENCE",
                   "point_forecast": "p50 (median head); MAE of p50; pinball = mean over p10, p50, p90",
                   "ridge": f"ridge (alpha {control['ridge_alpha']}) on log(1+wait), quantiles from training residuals",
                   "hgb": "three quantile-loss HistGradientBoosting heads, settings of config/model.yaml model.hgb",
                   "hybrid": "opd.models.hybrid.HybridModel on the 8 schema inputs (calendar off: NHAMCS has no date); "
                             "without the synthetic columns they are constants",
                   "real_only_inputs": {"ridge_and_hgb": list(control["real_numeric"]) + list(control["real_categorical"]),
                                        "hybrid": list(control["hybrid_real_inputs"])},
                   "synthetic_inputs": list(ns.SYNTHETIC_COLUMNS)},
        "preregistration": prereg or {"found": False},
        "scores": scores, "synthetic_vs_real_only": synth_effect, "vs_median": vs_median,
        "reading": _control_reading(synth_effect),
    }


def _control_reading(effect: dict) -> list[str]:
    lines = []
    for name, metrics in effect.items():
        for metric, c in metrics.items():
            lines.append(f"{name} {metric}: adding the synthetic columns -> {c['verdict']} (delta {c['delta']:+.3f}, 95% CI "
                         f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]); differences smaller than {c['ci_half_width']:.3f} cannot be detected")
    return lines


# ---------------------------------------------------------------------------------------------------------------
# README, rendered from the JSON files only
# ---------------------------------------------------------------------------------------------------------------
def render_readme(results: dict[str, dict]) -> str:
    out = ["# NHAMCS 2019 in the OPD schema: results", "",
           "Generated from the JSON files in this folder by `opd.cli.nhamcs_in_schema`; do not edit by hand.", "",
           f"**{LABEL}.** Nothing here describes an Indian outpatient clinic or the accuracy of a real hospital.", ""]
    if "leakage" in results:
        g = results["leakage"]
        guarantees = g["guarantees"]
        perm = guarantees["permutation_test"]
        out += ["## Leakage checks", "",
                f"- generator signature accepts the target: **{guarantees['target_in_signature']}**",
                f"- generator rejects a frame that holds the wait column: **{guarantees['rejects_a_frame_with_the_wait_column']}**",
                f"- shuffling the wait across rows ({perm['shuffles']} times) leaves the generated columns bit-identical: **{perm['all_bit_identical']}**",
                "", "Spearman correlation with the wait, hospital-block bootstrap 95% CI, and what other generator seeds give:", "",
                "| synthetic column | Spearman | 95% CI | via real covariates | remainder | other seeds mean (2.5%..97.5%) | this seed inside |",
                "|---|---|---|---|---|---|---|"]
        for column, r in g["spearman_with_wait"].items():
            o = r["other_seeds"]
            out.append(f"| {column} | {r['spearman']:+.3f} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['via_real_covariates_spearman']:+.3f} | "
                       f"{r['remainder_spearman']:+.3f} | {o['mean']:+.3f} ({o['p2_5']:+.3f}..{o['p97_5']:+.3f}) | {o['this_seed_inside']} |")
        ref = g["reference_real_column"]["arrival_hour"]
        out += ["", f"Reference: the REAL arrival_hour has Spearman {ref['spearman']:+.3f} (95% CI [{ref['ci_low']:+.3f}, {ref['ci_high']:+.3f}]).",
                "", g["reading"], ""]
    if "validate" in results:
        v = results["validate"]
        out += ["## Validation (`validate_frame`)", "", f"- rows: {v['rows']}; waits above 200 min: {v['waits_above_200']}; above 600 min: "
                f"{v['waits_above_600']}; equal to 0: {v['waits_equal_0']}; max {v['wait_max']:g}",
                f"- default check: {len(v['default_check_issues'])} issue(s): {'; '.join(v['default_check_issues']) or 'none'}",
                f"- with the data set's own wait range {v['wait_range_used']}: valid = **{v['valid_with_dataset_range']}**", f"- {v['handling']}", ""]
    if "clean" in results:
        c = results["clean"]
        out += ["## Cleaning", "", f"- the typo rule (wait > {c['typo_rule']['threshold_min']} divided by {c['typo_rule']['divisor']}) would wrongly "
                f"change **{c['waits_the_typo_rule_would_wrongly_change']}** real waits ({c['share_of_rows']:.1%} of rows)",
                f"- wait mean {c['wait_summary_original']['mean']:.1f} -> {c['wait_summary_after_typo_rule']['mean']:.1f}, p99 "
                f"{c['wait_summary_original']['p99']:.0f} -> {c['wait_summary_after_typo_rule']['p99']:.0f}, max "
                f"{c['wait_summary_original']['max']:.0f} -> {c['wait_summary_after_typo_rule']['max']:.0f}",
                f"- used: {c['used']}; waits unchanged: {c['wait_unchanged_when_labelled_false']}; steps: {c['steps_used_labelled_false']}", ""]
    if "end_to_end" in results:
        e = results["end_to_end"]
        out += ["## End to end (HybridModel -> model directory -> ServingPipeline, temporary SQLite store)", "",
                f"- hospitals train/calibration/test: {e['hospitals']}; rows: {e['rows']}; pipeline status: {e['pipeline']['status']}; "
                f"model files: {', '.join(e['model']['files'])}", "",
                "| record | actual wait | estimate | range | median | warnings |", "|---|---|---|---|---|---|"]
        for r in e["requests"]:
            out.append(f"| {r['record_id']} | {r['actual_wait_min']:g} | {r['estimate']:g} | {r['range']['low']:g}-{r['range']['high']:g} | "
                       f"{r['median']:g} | {'; '.join(r['warnings']) or 'none'} |")
        out += ["", e["reading"], ""]
    if "control" in results:
        k = results["control"]
        d = k["design"]
        out += ["## Control experiment (hospital-grouped CV) - a control, not a final test", "",
                f"{d['rows']} visits, {d['hospitals']} hospitals, {d['folds']} folds (GroupKFold, seed {d['fold_seed']}); "
                f"{d['bootstrap']['reps']} hospital-block bootstrap resamples. {d['verdict_rule']}.", "",
                "| model | inputs | MAE (min) | pinball | 80% coverage |", "|---|---|---|---|---|"]
        for key, s in k["scores"].items():
            name, kind = key.split("|")
            out.append(f"| {name} | {kind} | {s['mae']['value']:.2f} [{s['mae']['ci_low']:.2f}, {s['mae']['ci_high']:.2f}] | "
                       f"{s['pinball']['value']:.2f} [{s['pinball']['ci_low']:.2f}, {s['pinball']['ci_high']:.2f}] | "
                       f"{s['coverage_80']['value']:.2f} |")
        out += ["", "Adding the synthetic columns (real+synthetic minus real-only; negative = better):", "",
                "| model | metric | delta | 95% CI | relative improvement | verdict |", "|---|---|---|---|---|---|"]
        for name, metrics in k["synthetic_vs_real_only"].items():
            for metric, c in metrics.items():
                out.append(f"| {name} | {metric} | {c['delta']:+.3f} | [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | "
                           f"{c['relative_improvement']:+.1%} | {c['verdict']} |")
        out += ["", "Each variant against the global-median baseline (negative = better than the median):", "",
                "| variant | metric | delta | 95% CI | verdict |", "|---|---|---|---|---|"]
        for key, metrics in k["vs_median"].items():
            for metric, c in metrics.items():
                out.append(f"| {key.replace('|', ' / ')} | {metric} | {c['delta']:+.3f} | [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['verdict']} |")
        out += ["", *[f"- {line}" for line in k["reading"]], ""]
        pre = k.get("preregistration", {})
        out += [f"Pre-registration found: {pre.get('found')}; sha256 of its text: `{pre.get('sha256', 'n/a')}`.", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------
STEP_FILES = {"leakage": "leakage.json", "validate": "validation.json", "clean": "cleaning.json", "end_to_end": "end_to_end.json",
              "control": "control_experiment.json"}
STEP_ALIASES = {"e2e": "end_to_end"}


def write_readme(results_dir: Path) -> Path:
    loaded = {name: json.loads((results_dir / file).read_text(encoding="utf-8"))
              for name, file in STEP_FILES.items() if (results_dir / file).is_file()}
    path = results_dir / "README.md"
    path.write_text(render_readme(loaded), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", default="data,leakage,validate,clean,e2e,control")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None, help="keep the end-to-end model directory here (default: temporary)")
    args = parser.parse_args(argv)
    steps = {STEP_ALIASES.get(s.strip(), s.strip()) for s in args.steps.split(",")}
    settings = load_settings(args.config)
    root = project_root()
    out_dir, results_dir = root / settings["paths"]["out_dir"], root / settings["paths"]["results_dir"]
    if not nhamcs.available():
        raise SystemExit(f"NHAMCS files not found under {nhamcs.data_dir()}; see src/opd/data/nhamcs.py")
    visits = nhamcs.load_visits()
    frame = step_data(visits, settings, out_dir)
    csv_hash = sha256_file(out_dir / CSV_NAME)
    print(f"data: {len(frame)} rows, {frame['hospital'].nunique()} hospitals -> {out_dir}  (sha256 {csv_hash[:12]})")
    if "leakage" in steps:
        result = step_leakage(visits, frame, settings)
        write_json(results_dir / STEP_FILES["leakage"], result)
        print("leakage:", {k: v for k, v in result["guarantees"].items() if k != "permutation_test"},
              "permutation bit-identical:", result["guarantees"]["permutation_test"]["all_bit_identical"])
    if "validate" in steps:
        result = step_validate(frame, settings)
        write_json(results_dir / STEP_FILES["validate"], result)
        print("validate:", {k: result[k] for k in ("waits_above_200", "waits_above_600", "default_wait_out_of_range_rows", "valid_with_dataset_range")})
    cleaned = frame
    if steps & {"clean", "e2e", "control"}:
        cleaned, result = step_clean(frame, settings)
        if "clean" in steps:
            write_json(results_dir / STEP_FILES["clean"], result)
            print("clean: typo rule would wrongly change", result["waits_the_typo_rule_would_wrongly_change"], "real waits; used labelled=False")
    if "end_to_end" in steps:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            workdir = args.model_dir or Path(tmp)
            result = step_end_to_end(cleaned, settings, workdir, csv_sha256=csv_hash)
        write_json(results_dir / STEP_FILES["end_to_end"], result)
        for r in result["requests"]:
            print(f"e2e: actual {r['actual_wait_min']:g} -> estimate {r['estimate']} range {r['range']['low']}-{r['range']['high']} warnings {r['warnings']}")
    if "control" in steps:
        result = step_control(cleaned, settings, prereg=prereg_record(settings))
        write_json(results_dir / STEP_FILES["control"], result)
        print("\n".join(result["reading"]))
    print("README:", write_readme(results_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
