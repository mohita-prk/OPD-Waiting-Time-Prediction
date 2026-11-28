"""When should the model be retrained? One place that turns monitoring output into a decision.

Inputs are plain dictionaries: the drift report (from ``drift_report``) and, when the API has
collected feedback, the live metrics (from the API's ``/metrics``). A scheduled job calls
``should_retrain`` every night; it never retrains by itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RetrainDecision:
    retrain: bool
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"retrain": self.retrain, "reasons": self.reasons}


def should_retrain(drift: dict | None, live: dict | None, cfg: dict) -> RetrainDecision:
    policy = cfg["retraining"]
    reasons: list[str] = []

    if drift and drift.get("status") != "insufficient_data":
        # Features flagged by the drift tests (KS / Wasserstein / chi-squared), not by PSI.
        # The config key keeps its old name ``psi_alert_features``; it is the count threshold.
        drifted = drift.get("drifted_features", drift.get("alert_features", []))
        if len(drifted) >= policy["psi_alert_features"]:
            reasons.append(f"drift: {len(drifted)} feature(s) flagged by the drift tests "
                           f"({', '.join(drifted)})")

    if live and live.get("n_feedback", 0) >= policy["min_feedback"]:
        coverage = live.get("coverage")
        if coverage is not None and coverage < policy["min_coverage"]:
            reasons.append(
                f"live coverage {coverage:.0%} is below {policy['min_coverage']:.0%} "
                f"({live['n_feedback']} outcomes)"
            )

    return RetrainDecision(retrain=bool(reasons), reasons=reasons)
