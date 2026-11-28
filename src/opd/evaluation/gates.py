"""Promotion gates: a challenger replaces the champion only if it passes every check.

The checks work on pooled backtest metrics (``BacktestReport.pooled``), so a model cannot win
by being better on average while getting worse for one wing or department.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GateDecision:
    promote: bool
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"promote": self.promote, "checks": self.checks, "reasons": self.reasons}


def evaluate_promotion(candidate: dict, champion: dict, cfg: dict, *, check_coverage: bool = True,
                       significance: dict | None = None, require_significance: bool = False) -> GateDecision:
    """Compare two pooled metric dicts using the thresholds in ``cfg['gates']``.

    ``check_coverage=False`` skips the interval-coverage check, for models whose intervals are
    only calibrated later (conformal step); the full gate then runs on the calibrated pipeline.
    With ``check_coverage=True`` a candidate that reports no coverage FAILS: silence is not a pass.

    ``significance`` is the result of ``significance.compare`` for candidate vs champion. The check passes
    when the verdict is BETTER, or NO DETECTABLE DIFFERENCE with a point difference that is not worse
    (non-inferiority). ``require_significance=True`` makes a missing result a FAIL.
    """
    gates = cfg["gates"]
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    needed = champion["mae"] * (1.0 - gates["min_mae_improvement"])
    checks["mae_improvement"] = candidate["mae"] <= needed
    reasons.append(
        f"MAE {candidate['mae']:.2f} vs champion {champion['mae']:.2f} "
        f"(needs <= {needed:.2f}): {'pass' if checks['mae_improvement'] else 'FAIL'}"
    )

    for group in ("wing_mae", "department_mae"):
        worst_name, worst_ratio, missing = None, float("-inf"), []
        for name, champion_value in champion.get(group, {}).items():
            candidate_value = candidate.get(group, {}).get(name)
            if candidate_value is None or candidate_value != candidate_value:
                missing.append(name)                       # a group the champion has and the candidate lacks
                continue
            if champion_value <= 0:
                continue
            ratio = candidate_value / champion_value - 1.0
            if ratio > worst_ratio:
                worst_name, worst_ratio = name, ratio
        comparable = worst_name is not None
        ok = comparable and not missing and worst_ratio <= gates["max_group_regression"]
        checks[f"no_{group}_regression"] = ok
        if not comparable:
            reasons.append(f"{group}: no comparable group (candidate lacks {missing or 'all'}): FAIL")
        else:
            reasons.append(
                f"{group}: worst change {worst_ratio:+.1%} ({worst_name}), limit +{gates['max_group_regression']:.0%}"
                + (f", missing for candidate: {missing}" if missing else "") + f": {'pass' if ok else 'FAIL'}")

    margin = candidate["underestimation_rate"] - champion["underestimation_rate"]
    checks["underestimation"] = margin <= gates["max_underestimation_regression"]
    reasons.append(f"underestimation rate change {margin:+.1%}: "
                   f"{'pass' if checks['underestimation'] else 'FAIL'}")

    if check_coverage:
        low, high = gates["coverage_band"]
        value = candidate.get("coverage")
        checks["coverage_in_band"] = value is not None and value == value and low <= value <= high
        reasons.append("coverage not reported: FAIL" if value is None else
                       f"coverage {value:.1%} in [{low:.0%}, {high:.0%}]: "
                       f"{'pass' if checks['coverage_in_band'] else 'FAIL'}")

    if significance is not None or require_significance:
        if significance is None:
            checks["mae_ci"] = False
            reasons.append("no significance result supplied: FAIL")
        else:
            ok = significance["verdict"] == "BETTER" or (
                significance["verdict"] == "NO DETECTABLE DIFFERENCE" and significance["delta"] <= 0)
            checks["mae_ci"] = ok
            reasons.append(f"MAE difference {significance['delta']:+.2f} min, 95% CI [{significance['ci_low']:+.2f}, "
                           f"{significance['ci_high']:+.2f}], verdict {significance['verdict']}: {'pass' if ok else 'FAIL'}")

    return GateDecision(promote=all(checks.values()), checks=checks, reasons=reasons)
