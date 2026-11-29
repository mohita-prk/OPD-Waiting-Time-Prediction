"""When should the model be retrained? One place that turns monitoring output into a decision.

Inputs are plain dictionaries: the drift report (from ``drift_report``) and, when the API has
collected feedback, the live metrics (from the API's ``/metrics``). A scheduled job calls
``should_retrain`` every night; it never retrains by itself.

The V4 monitor report (``live_monitor.v4_monitor_report``) can also be passed: a per-group ``bias_high`` alert (the median
``log((estimate+1)/(actual+1))`` of a calibration group is outside the allowed band) held for at least
``PERSISTENT_GROUP_MIN_N`` outcomes is a persistent shift that an online offset only patches, so it asks for a retrain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PERSISTENT_GROUP_MIN_N = 50          # outcomes a per-group bias alert must rest on before it asks for a retrain
GROUP_BIAS_ALERT = "bias_high"       # ``live_monitor.BIAS_HIGH``; written out so this module keeps no serving import


@dataclass
class RetrainDecision:
    retrain: bool
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"retrain": self.retrain, "reasons": self.reasons}


def should_retrain(drift: dict | None, live: dict | None, cfg: dict, monitor: dict | None = None) -> RetrainDecision:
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

    for alert in (monitor or {}).get("alerts", []):
        slice_ = alert.get("slice") or {}
        if (alert.get("code") == GROUP_BIAS_ALERT and slice_.get("level") == "group"
                and int(alert.get("n") or 0) >= PERSISTENT_GROUP_MIN_N):
            reasons.append(f"persistent_group_shift: group {slice_.get('key')} median log ratio {alert.get('value'):+.2f} "
                           f"over {int(alert['n'])} outcomes (band {alert.get('threshold')})")

    return RetrainDecision(retrain=bool(reasons), reasons=reasons)
