"""``should_retrain(..., monitor)``: a per-group ``bias_high`` alert with n >= 50 asks for a retrain (reason persistent_group_shift)."""

import pytest

from opd.monitoring.retrain_policy import should_retrain

CFG = {"retraining": {"psi_alert_features": 2, "min_feedback": 50, "min_coverage": 0.7}}


def alert(code="bias_high", level="group", key="Paediatrics|New Wing", n=50, value=0.31):
    return {"code": code, "slice": {"model_version": "v", "arm": "champion", "path": "primary", "level": level, "key": key},
            "n": n, "value": value, "threshold": 0.2, "message": "m"}


def report(*alerts):
    return {"profile": "v4", "versions": [], "models": [], "alerts": list(alerts)}


def test_exactly_50_outcomes_retrains_and_names_the_group_but_49_does_not():
    yes = should_retrain(None, None, CFG, report(alert(n=50)))
    assert yes.retrain and len(yes.reasons) == 1
    assert yes.reasons[0].startswith("persistent_group_shift") and "Paediatrics|New Wing" in yes.reasons[0]
    assert not should_retrain(None, None, CFG, report(alert(n=49))).retrain


@pytest.mark.parametrize("other", [alert(code="coverage_low"), alert(code="group_coverage_low"), alert(code="aci_stuck_at_bound"),
                                   alert(code="stale_model", level="model", n=500), alert(level="version", key=None),
                                   alert(level="unit", key="default|New Wing|General")])
def test_other_alert_codes_and_levels_are_ignored(other):
    decision = should_retrain(None, None, CFG, report(other))
    assert not decision.retrain and decision.reasons == []


def test_monitor_none_or_empty_changes_nothing_and_reasons_accumulate_with_the_others():
    live = {"n_feedback": 100, "coverage": 0.5}
    assert should_retrain(None, live, CFG).as_dict() == should_retrain(None, live, CFG, None).as_dict() == should_retrain(None, live, CFG, {}).as_dict()
    assert not should_retrain(None, None, CFG, report()).retrain
    both = should_retrain(None, live, CFG, report(alert(key="A|B"), alert(key="C|D", n=80)))
    assert both.retrain and len(both.reasons) == 3 and both.reasons[0].startswith("live coverage")
