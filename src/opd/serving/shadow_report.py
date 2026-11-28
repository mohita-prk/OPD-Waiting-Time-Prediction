"""Champion vs challenger on live traffic: the challenger predicts silently and is never shown."""

from __future__ import annotations

import numpy as np
import pandas as pd

from opd.evaluation.significance import NO_DIFFERENCE, day_block_bootstrap, verdict
from opd.serving.store import Store

MIN_PAIRED_OUTCOMES = 100       # below this many paired outcomes no verdict is given ('insufficient evidence')
INSUFFICIENT_EVIDENCE = "insufficient evidence"


def shadow_report(store: Store) -> dict:
    joined = store.shadow_joined()
    if joined.empty:
        return {"status": "no_shadow_data", "n_shadow": 0, "n_with_outcome": 0}
    result: dict = {"n_shadow": int(len(joined)),
                    "champion_version": str(joined["champion_version"].iloc[-1]),
                    "shadow_version": str(joined["shadow_version"].iloc[-1])}
    labelled = joined.dropna(subset=["actual_wait_min"])
    result["n_with_outcome"] = int(len(labelled))
    if labelled.empty:
        return {**result, "status": "waiting_for_outcomes"}

    y = labelled["actual_wait_min"].to_numpy(dtype=float)
    champion_error = np.abs(labelled["p50_raw"].to_numpy(dtype=float) - y)
    shadow_error = np.abs(labelled["shadow_p50"].to_numpy(dtype=float) - y)
    champion_mae, shadow_mae = float(champion_error.mean()), float(shadow_error.mean())
    result.update({
        "champion_mae": champion_mae,
        "shadow_mae": shadow_mae,
        "shadow_wins_share": float(np.mean(shadow_error < champion_error)),
        "shadow_improvement": (champion_mae - shadow_mae) / champion_mae if champion_mae else 0.0,
    })
    result["status"] = "shadow_better" if shadow_mae < champion_mae * 0.95 else "champion_holds"
    return result


def paired_report(frame: pd.DataFrame, cfg: dict, *, min_paired: int = MIN_PAIRED_OUTCOMES) -> dict:
    """V4 shadow mode: challenger versus champion on the SAME requests (``Store.shadow_joined_v4``).

    The difference per request is ``|challenger p50 - actual| - |champion p50 - actual|`` (negative = the challenger is
    closer). Its 95% interval is the day-block bootstrap of ``opd.evaluation.significance`` (rows of one day are not
    independent), and the verdict uses that module's rule (protocol section 6): BETTER needs the whole interval below 0
    and a relative MAE gain of at least ``gates.min_mae_improvement``; WORSE needs the interval above 0; anything else is
    NO DETECTABLE DIFFERENCE. With fewer than ``min_paired`` paired outcomes there is no verdict at all.
    Coverage of each arm and the width ratio (challenger / champion mean range width) are reported on the same rows.
    """
    labelled = frame.dropna(subset=["actual_wait_min"]) if len(frame) else frame
    n_paired = int(len(labelled))
    result: dict = {"n_shadow": int(len(frame)), "n_paired": n_paired, "min_paired": int(min_paired)}
    if n_paired == 0:
        return {**result, "status": INSUFFICIENT_EVIDENCE.replace(" ", "_"), "verdict": None,
                "message": f"{INSUFFICIENT_EVIDENCE}: no paired outcomes yet"}
    y = labelled["actual_wait_min"].to_numpy(dtype=float)
    champion = labelled["p50"].to_numpy(dtype=float)
    challenger = labelled["challenger_p50"].to_numpy(dtype=float)
    champion_error, challenger_error = np.abs(champion - y), np.abs(challenger - y)

    def covered(low: str, high: str) -> float:
        return float(np.mean((y >= labelled[low].to_numpy(dtype=float)) & (y <= labelled[high].to_numpy(dtype=float))))

    champion_width = float(np.mean(labelled["p90"] - labelled["p10"]))
    challenger_width = float(np.mean(labelled["challenger_p90"] - labelled["challenger_p10"]))
    champion_mae, challenger_mae = float(champion_error.mean()), float(challenger_error.mean())
    result.update({
        "champion_version": str(labelled["champion_version"].iloc[-1]),
        "challenger_version": str(labelled["challenger_version"].iloc[-1]),
        "champion_mae": champion_mae, "challenger_mae": challenger_mae,
        "champion_coverage": covered("p10", "p90"), "challenger_coverage": covered("challenger_p10", "challenger_p90"),
        "width_ratio": challenger_width / champion_width if champion_width else None,
    })
    if n_paired < min_paired:
        return {**result, "status": INSUFFICIENT_EVIDENCE.replace(" ", "_"), "verdict": None,
                "message": f"{INSUFFICIENT_EVIDENCE}: {n_paired} paired outcomes, at least {min_paired} are needed for a verdict"}
    boot = cfg["evaluation"]["bootstrap"]
    dates = pd.to_datetime(labelled["created_at"].astype(str).str.slice(0, 10))
    diff = day_block_bootstrap(challenger_error - champion_error, dates.to_numpy(), block_days=boot["block_days"],
                               reps=boot["reps"], seed=boot["seed"])
    relative = (champion_mae - challenger_mae) / champion_mae if champion_mae else 0.0
    call = verdict(diff["ci_low"], diff["ci_high"], relative, cfg["gates"]["min_mae_improvement"])
    result.update({"delta_mae": diff["mean"], "ci_low": diff["ci_low"], "ci_high": diff["ci_high"],
                   "ci_half_width": (diff["ci_high"] - diff["ci_low"]) / 2, "relative_improvement": relative,
                   "n_days": diff["n_days"], "status": "verdict", "verdict": call})
    if call == NO_DIFFERENCE:
        result["message"] = f"differences smaller than {result['ci_half_width']:.1f} min cannot be detected"
    return result


def shadow_report_v4(store: Store, cfg: dict) -> dict:
    """``paired_report`` over the database."""
    return paired_report(store.shadow_joined_v4(), cfg)
