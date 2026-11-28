"""Train, compare, gate, package and register the v2 models.

    python -m opd.cli.train

Steps: tune on windows up to June -> backtest every candidate on all windows -> decide the
calendar-feature question from the stable windows only -> promotion gate against the best old
model -> fit the final models on months before the last one (the last month is held out for
conformal calibration) -> write ``models/champion`` and ``models/challenger`` -> log to MLflow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import opd
from opd.cli.backtest import report_to_json
from opd.cli.prepare import frame_sha256
from opd.config import is_v4, load_config, project_root
from opd.data.schema import NUMERIC_FEATURES, TARGET
from opd.evaluation.backtest import decision_backtest, prepare_frame
from opd.evaluation.candidates import legacy_factories
from opd.evaluation.gates import evaluate_promotion
from opd.evaluation.significance import compare_in_report
from opd.features.engineering import build_features
from opd.models.candidates import GLMCandidate, HybridCandidate, PlainGBMCandidate, tune_hybrid
from opd.models.exceedance import ExceedanceModel, exceedance_settings
from opd.models.glm_fallback import GammaGLMFallback
from opd.models.hybrid import HybridModel
from opd.models.plain_gbm import PlainQuantileGBM
from opd.registry import manifest as manifest_io
from opd.registry import tracking

CALIBRATION_FILE = "calibration_set.csv"
FALLBACK_CALIBRATION_FILE = "calibration_fallback.csv"     # the GLM's own held-out predictions (V4 degraded mode)
VERSION = opd.__version__


def choose_calendar(report, margin: float = 0.01) -> bool:
    """Keep the calendar features only if they lower the *stable-period* MAE by at least 1%."""
    with_cal = report.periods["hybrid"]["stable"]["mae"]
    without = report.periods["hybrid_nocal"]["stable"]["mae"]
    return with_cal < without * (1.0 - margin)


def split_final(frame: pd.DataFrame, last_month: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Everything before ``last_month`` trains the model; ``last_month`` is held out."""
    data = prepare_frame(frame)
    return (data[data["_month"] < last_month].copy(), data[data["_month"] == last_month].copy())


def fit_final(frame: pd.DataFrame, cfg: dict, use_calendar: bool) -> dict:
    """Fit the hybrid champion and the plain-GBM challenger; return models and held-out rows."""
    train, held_out = split_final(frame, cfg["evaluation"]["last_test_month"])
    kind, default = cfg["baseline"]["kind"], cfg["features"]["default_avg_consult_min"]
    features = build_features(train, baseline_kind=kind, default_consult_min=default)
    seed = cfg["model"]["random_state"]
    hybrid = HybridModel(cfg["model"]["hgb"], use_calendar=use_calendar, seed=seed)
    hybrid.fit(features, train[TARGET])
    plain = PlainQuantileGBM(cfg["model"]["hgb"], use_calendar=use_calendar, seed=seed)
    plain.fit(features, train[TARGET])
    glm_cfg = cfg["model"]["glm"]
    glm = GammaGLMFallback(alpha=glm_cfg["alpha"], max_iter=glm_cfg["max_iter"])
    glm.fit(features, train[TARGET])
    return {"hybrid": hybrid, "plain": plain, "glm": glm, "train": train, "held_out": held_out}


def held_out_predictions(model, held_out: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    kind, default = cfg["baseline"]["kind"], cfg["features"]["default_avg_consult_min"]
    quantiles = model.predict_quantiles(build_features(held_out, baseline_kind=kind,
                                                       default_consult_min=default))
    return pd.DataFrame({"record_id": held_out["record_id"].to_numpy(),
                         "wing": held_out["wing"].to_numpy(),
                         "actual": held_out[TARGET].to_numpy(), **quantiles.to_dict("list")})


def write_fallback_calibration(directory: Path, fallback, held_out: pd.DataFrame, cfg: dict) -> str:
    """Write the fallback GLM's OWN held-out predictions next to the model and return the file name (for the manifest).

    Degraded mode then calibrates the GLM's range on the GLM's own errors instead of borrowing the hybrid's margin.
    Columns: those of ``held_out_predictions`` plus ``department``, so a V4 group (department|wing) can be mapped.
    """
    held = held_out_predictions(fallback, held_out, cfg)
    held.insert(2, "department", held_out["department"].to_numpy())
    directory.mkdir(parents=True, exist_ok=True)
    held.to_csv(directory / FALLBACK_CALIBRATION_FILE, index=False)
    return FALLBACK_CALIBRATION_FILE


def fit_exceedance(fitted: dict, cfg: dict, use_calendar: bool) -> ExceedanceModel:
    """V4: P(wait > t) classifiers on the hybrid's own feature matrix. They are fit on the rows that fit the hybrid; the
    isotonic maps use the model's calibration fold (``fitted['held_out']``, the last month), never the fitting rows."""
    settings = exceedance_settings()
    kind, default = cfg["baseline"]["kind"], cfg["features"]["default_avg_consult_min"]
    train, held = fitted["train"], fitted["held_out"]
    model = ExceedanceModel(settings["thresholds"], settings["hgb"], seed=settings["seed"], use_calendar=use_calendar)
    return model.fit_from_features(
        build_features(train, baseline_kind=kind, default_consult_min=default), train[TARGET],
        build_features(held, baseline_kind=kind, default_consult_min=default), held[TARGET],
        fit_ids=train["record_id"].to_numpy(), cal_ids=held["record_id"].to_numpy())


def decide_promotion(gate_promote: bool, bootstrap: bool, *, v4: bool, allow_unvalidated: bool) -> tuple[bool, str | None]:
    """``(promoted, note)``. V3: a first model ships whatever the gate says (``promote or bootstrap``). V4: a first model
    that FAILS the gate ships only with ``--allow-unvalidated-bootstrap``; it is then recorded with gate_passed False so
    that serving carries the 'unvalidated_model' warning."""
    if gate_promote:
        return True, None
    if not bootstrap:
        return False, None
    if not v4:
        return True, "bootstrap champion (gate failed)"
    if allow_unvalidated:
        return True, "unvalidated bootstrap champion shipped on request (gate failed)"
    return False, "first model failed the gate and --allow-unvalidated-bootstrap was not given: nothing shipped"


def _headline_metrics(pooled: dict) -> dict[str, float]:
    keep = ("mae", "rmse", "bias", "underestimation_rate", "high_wait_mae", "coverage",
            "mean_width_min", "pinball")
    return {k: pooled[k] for k in keep if k in pooled}


def run(out_dir: Path, track: bool = True, allow_unvalidated_bootstrap: bool = False) -> dict:
    root = project_root()
    cfg = load_config(root)
    frame = pd.read_csv(root / cfg["paths"]["work_dir"] / "labelled.csv")
    data_hash = frame_sha256(frame)

    best, tuning = tune_hybrid(frame, cfg)
    cfg["model"]["hgb"].update(best)

    factories = legacy_factories(cfg)
    factories.update({
        "hybrid": lambda: HybridCandidate(cfg, use_calendar=True, name="hybrid"),
        "hybrid_nocal": lambda: HybridCandidate(cfg, use_calendar=False, name="hybrid_nocal"),
        "plain_gbm": lambda: PlainGBMCandidate(cfg),
        "glm": lambda: GLMCandidate(cfg),
    })
    report = decision_backtest(factories, frame, cfg)     # select months only; never the final month

    use_calendar = choose_calendar(report)
    chosen = "hybrid" if use_calendar else "hybrid_nocal"
    cfg["features"]["use_calendar"] = use_calendar

    incumbent_name = cfg["gates"]["comparator"]            # fixed in the protocol, not chosen by results
    # Raw quantile heads under-cover (that is what conformal calibration fixes), so interval
    # coverage is gated later, on the calibrated pipeline (opd.cli.benchmark).
    significance = compare_in_report(report.predictions, chosen, incumbent_name, cfg)
    decision = evaluate_promotion(report.pooled[chosen], report.pooled[incumbent_name], cfg,
                                  check_coverage=False, significance=significance, require_significance=True)

    fitted = fit_final(frame, cfg, use_calendar)
    champion_dir = root / cfg["registry"]["champion_dir"]
    challenger_dir = root / cfg["registry"]["challenger_dir"]
    ranges = manifest_io.feature_ranges(fitted["train"], list(NUMERIC_FEATURES))
    config_record = {"use_calendar": use_calendar, "hgb": cfg["model"]["hgb"],
                     "baseline_kind": cfg["baseline"]["kind"], "train_rows": int(len(fitted["train"])),
                     "held_out_rows": int(len(fitted["held_out"])),
                     "linear_coefficients": fitted["hybrid"].baseline_.coefficients_,
                     "linear_terms_dropped_by_sign_guard": fitted["hybrid"].baseline_.dropped_,
                     "gate_passed": bool(decision.promote)}      # False when this is only a first (bootstrap) champion

    bootstrap = not (champion_dir / manifest_io.MANIFEST_NAME).exists()
    v4 = is_v4(cfg)
    promoted, promotion_note = decide_promotion(bool(decision.promote), bootstrap, v4=v4,
                                                allow_unvalidated=allow_unvalidated_bootstrap)
    champion = None
    if promoted:
        held = held_out_predictions(fitted["hybrid"], fitted["held_out"], cfg)
        champion_dir.mkdir(parents=True, exist_ok=True)
        held.to_csv(champion_dir / CALIBRATION_FILE, index=False)
        fallback_calibration = write_fallback_calibration(champion_dir, fitted["glm"], fitted["held_out"], cfg)
        exceedance = fit_exceedance(fitted, cfg, use_calendar) if v4 else None
        champion = manifest_io.write_model_dir(
            champion_dir, fitted["hybrid"], kind="hybrid", version=VERSION, data_sha256=data_hash,
            metrics=_headline_metrics(report.pooled[chosen]), ranges=ranges,
            calibration=CALIBRATION_FILE, fallback_model=fitted["glm"], config=config_record,
            gate_passed=bool(decision.promote), fallback_calibration=fallback_calibration,
            exceedance_model=exceedance)
    held_plain = held_out_predictions(fitted["plain"], fitted["held_out"], cfg)
    challenger_dir.mkdir(parents=True, exist_ok=True)
    held_plain.to_csv(challenger_dir / CALIBRATION_FILE, index=False)
    manifest_io.write_model_dir(
        challenger_dir, fitted["plain"], kind="plain_gbm", version=VERSION, data_sha256=data_hash,
        metrics=_headline_metrics(report.pooled["plain_gbm"]), ranges=ranges,
        calibration=CALIBRATION_FILE, config=config_record)

    result = {
        "tuning": tuning.to_dict("records"),
        "chosen_hgb_params": best,
        "calendar_features_kept": use_calendar,
        "calendar_ablation_stable_mae": {
            "with_calendar": report.periods["hybrid"]["stable"]["mae"],
            "without_calendar": report.periods["hybrid_nocal"]["stable"]["mae"]},
        "incumbent": incumbent_name,
        "decision": {**decision.as_dict(), "bootstrap_champion": bootstrap and not decision.promote and promoted,
                     "promotion_note": promotion_note},
        "gate_passed": bool(decision.promote),
        "significance_vs_incumbent": significance,
        "backtest": report_to_json(report),
        "linear_baseline": config_record["linear_coefficients"],
        "champion_version": champion.version if champion else "unchanged",
    }
    if track:
        run_info = tracking.log_training_session(
            cfg, run_name="opd-pulse-v2-training",
            params={"data_sha256": data_hash, "chosen_hgb": best, "use_calendar": use_calendar,
                    "baseline_kind": cfg["baseline"]["kind"], "windows": report.settings["windows"]},
            tags={"stage": "training", "promoted": str(promoted)},
            candidates={n: _headline_metrics(p) for n, p in report.pooled.items()},
            decision=decision.as_dict(),
            artifact_dirs={"champion": champion_dir, "challenger": challenger_dir})
        result["mlflow"] = run_info
        if promoted:
            result["registry"] = tracking.register_model(
                cfg, run_id=run_info["run_id"], artifact_path="champion", alias="champion",
                description=f"hybrid {VERSION}; data {data_hash[:12]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_report.json").write_text(json.dumps(result, indent=2, default=float),
                                               encoding="utf-8")
    report.windows.to_csv(out_dir / "train_backtest_windows.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/benchmarks")
    parser.add_argument("--no-tracking", action="store_true", help="skip MLflow logging")
    parser.add_argument("--allow-unvalidated-bootstrap", action="store_true",
                        help="V4 profile: ship a FIRST model even though it failed the promotion gate (recorded with "
                             "gate_passed False; serving then warns 'unvalidated_model')")
    args = parser.parse_args()
    result = run(project_root() / args.out, track=not args.no_tracking,
                 allow_unvalidated_bootstrap=args.allow_unvalidated_bootstrap)
    pooled = result["backtest"]["pooled"]
    for name, metrics in pooled.items():
        print(f"{name:16s} MAE {metrics['mae']:6.2f}  bias {metrics['bias']:+6.2f}  "
              f"under {metrics['underestimation_rate']:.1%}"
              + (f"  coverage {metrics['coverage']:.1%}" if "coverage" in metrics else ""))
    print("gate:", "PASS" if result["decision"]["promote"] else "FAIL", "| calendar kept:",
          result["calendar_features_kept"], "| champion:", result["champion_version"])
    for reason in result["decision"]["reasons"]:
        print("  -", reason)


if __name__ == "__main__":
    main()
