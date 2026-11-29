"""Backtest engine, metrics and gates (Mohita)."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_synthetic_frame

from opd.config import load_config
from opd.evaluation import backtest as backtest_module
from opd.evaluation.backtest import (
    LEGACY_WINDOW,
    ProtocolError,
    Window,
    assert_window_order,
    decision_backtest,
    legacy_window,
    month_windows,
    prepare_frame,
    run_backtest,
)
from opd.evaluation.candidates import PhysicsBaselineCandidate, legacy_factories
from opd.evaluation.gates import evaluate_promotion
from opd.evaluation.metrics import pinball_loss, summarise


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def data():
    frame = make_synthetic_frame(n=600, seed=5, months=8)
    frame["source"] = np.where(pd.to_datetime(frame["date"]).dt.month <= 6, "train", "later")
    return frame


def test_windows_never_look_ahead(data):
    prepared = prepare_frame(data)
    windows = month_windows(prepared, 4, 8)
    assert [w.name for w in windows] == [f"2026-0{m}" for m in range(4, 9)]
    for window in windows:
        last_train = prepared.loc[window.train, "_date"].max()
        first_cal = prepared.loc[window.calibration, "_date"].min()
        last_cal = prepared.loc[window.calibration, "_date"].max()
        first_test = prepared.loc[window.test, "_date"].min()
        assert last_train < first_cal <= last_cal < first_test
        assert not set(window.train) & set(window.test)


def test_legacy_window_matches_the_old_protocol(data):
    prepared = prepare_frame(data)
    window = legacy_window(prepared, 0.70)
    later = prepared.index[prepared["source"] == "later"]
    assert window.name == LEGACY_WINDOW
    assert len(window.test) == len(later) - int(len(later) * 0.70)
    assert prepared.loc[window.test, "_date"].min() >= prepared.loc[window.calibration, "_date"].max()


def test_backtest_scores_each_candidate_on_each_window(cfg, data):
    factories = {"baseline": lambda: PhysicsBaselineCandidate("simple")}
    report = run_backtest(factories, data, cfg)
    assert set(report.windows["window"]) == set(report.settings["windows"])
    assert report.pooled["baseline"]["n"] == len(
        report.predictions[(report.predictions["candidate"] == "baseline")
                           & (report.predictions["window"] != LEGACY_WINDOW)])
    assert set(report.periods["baseline"]) == {"stable", "drift"}
    assert "baseline" in report.legacy


def test_non_online_candidates_cannot_see_the_target(cfg, data):
    """Shuffling the actual waits of a test month must not change what a candidate predicts."""
    shuffled = data.copy()
    rng = np.random.default_rng(0)
    test_rows = pd.to_datetime(shuffled["date"]).dt.month >= 6
    shuffled.loc[test_rows, "wait_min"] = rng.permutation(shuffled.loc[test_rows, "wait_min"].to_numpy())

    factories = legacy_factories(cfg)
    factories = {"rf": factories["rf"], "hgb": factories["hgb"]}
    first = run_backtest(factories, data, cfg, first_month=7, last_month=8, include_legacy=False)
    # Only the month being predicted is shuffled; earlier months stay identical because the
    # candidate may legitimately learn from them.
    only_july = data.copy()
    july = pd.to_datetime(only_july["date"]).dt.month == 7
    only_july.loc[july, "wait_min"] = rng.permutation(only_july.loc[july, "wait_min"].to_numpy())
    second = run_backtest(factories, only_july, cfg, first_month=7, last_month=7, include_legacy=False)
    for name in factories:  # noqa: B007 - used inside the query strings below
        a = first.predictions.query("candidate == @name and window == '2026-07'")["p50"].to_numpy()
        b = second.predictions.query("candidate == @name and window == '2026-07'")["p50"].to_numpy()
        np.testing.assert_allclose(a, b)


def test_online_candidates_get_actuals_only_through_feedback(cfg, data):
    calls = {}

    class Online:
        name, has_interval = "online", False

        def fit(self, train, calibration):
            calls["fit_columns"] = set(train.columns)

        def predict_with_feedback(self, frame, actuals):
            calls["predict_columns"] = set(frame.columns)
            calls["actuals"] = len(actuals)
            p50 = np.full(len(frame), 50.0)
            return pd.DataFrame({"p10": p50, "p50": p50, "p90": p50}, index=frame.index)

    run_backtest({"online": Online}, data, cfg, first_month=7, last_month=7, include_legacy=False)
    assert "wait_min" in calls["fit_columns"]
    assert "wait_min" not in calls["predict_columns"]
    assert calls["actuals"] > 0


def test_no_windows_is_an_error(cfg):
    frame = make_synthetic_frame(n=50, seed=1, months=1)
    with pytest.raises(ValueError, match="No usable backtest windows"):
        run_backtest({"b": lambda: PhysicsBaselineCandidate()}, frame, cfg, include_legacy=False)


def test_pinball_loss_penalises_underprediction_by_the_quantile():
    y = np.array([100.0])
    assert pinball_loss(y, np.array([60.0]), 0.9) == pytest.approx(0.9 * 40)
    assert pinball_loss(y, np.array([140.0]), 0.9) == pytest.approx(0.1 * 40)


def test_summary_reports_underestimation_coverage_and_groups():
    frame = pd.DataFrame({"wing": ["Old Wing", "New Wing", "New Wing", "Annexe"],
                          "department": ["General"] * 4})
    y = pd.Series([100.0, 100.0, 150.0, 20.0])
    q = pd.DataFrame({"p10": [80.0, 60.0, 100.0, 10.0], "p50": [90.0, 70.0, 130.0, 25.0],
                      "p90": [120.0, 90.0, 170.0, 40.0]})
    s = summarise(frame, y, q, has_interval=True, margin=15.0, high_wait=140.0)
    assert s["underestimation_rate"] == pytest.approx(0.5)     # 70 vs 100, 130 vs 150
    assert s["coverage"] == pytest.approx(0.75)                # 100 not inside [60, 90]
    assert s["wing_mae"]["New Wing"] == pytest.approx(25.0)
    assert s["high_wait_n"] == 1 and s["high_wait_mae"] == pytest.approx(20.0)
    assert s["bias"] < 0


def test_estimate_column_is_scored_instead_of_p50():
    frame = pd.DataFrame({"wing": ["Old Wing"], "department": ["General"]})
    q = pd.DataFrame({"p10": [50.0], "p50": [60.0], "p90": [90.0], "estimate": [70.0]})
    s = summarise(frame, pd.Series([70.0]), q, has_interval=True)
    assert s["mae"] == 0.0 and s["mae_p50"] == pytest.approx(10.0)


def make_metrics(mae, wing=None, department=None, under=0.10, coverage=None):
    out = {"mae": mae, "wing_mae": wing or {"Old Wing": mae, "New Wing": mae},
           "department_mae": department or {"General": mae}, "underestimation_rate": under}
    if coverage is not None:
        out["coverage"] = coverage
    return out


def test_gate_promotes_a_clearly_better_model(cfg):
    decision = evaluate_promotion(make_metrics(8.0, coverage=0.8), make_metrics(10.0), cfg)
    assert decision.promote and all(decision.checks.values())


def test_gate_blocks_small_improvement_group_regression_and_bad_coverage(cfg):
    assert not evaluate_promotion(make_metrics(9.8), make_metrics(10.0), cfg).promote
    worse_wing = make_metrics(7.0, wing={"Old Wing": 5.0, "New Wing": 12.0})
    champion = make_metrics(10.0, wing={"Old Wing": 10.0, "New Wing": 10.0})
    decision = evaluate_promotion(worse_wing, champion, cfg)
    assert not decision.promote and not decision.checks["no_wing_mae_regression"]
    assert not evaluate_promotion(make_metrics(7.0, coverage=0.4), make_metrics(10.0), cfg).promote
    assert not evaluate_promotion(make_metrics(7.0, under=0.4), make_metrics(10.0), cfg).promote


def test_gate_reports_the_true_worst_group_change_even_when_all_improve(cfg):
    better = make_metrics(7.0, wing={"Old Wing": 8.0, "New Wing": 9.0})
    champion = make_metrics(10.0, wing={"Old Wing": 10.0, "New Wing": 10.0})
    decision = evaluate_promotion(better, champion, cfg)
    assert any("-10.0%" in reason and "New Wing" in reason for reason in decision.reasons)


def test_gate_can_skip_the_coverage_check_for_uncalibrated_models(cfg):
    metrics = make_metrics(7.0, coverage=0.4)
    assert not evaluate_promotion(metrics, make_metrics(10.0), cfg).promote
    assert evaluate_promotion(metrics, make_metrics(10.0), cfg, check_coverage=False).promote


def test_candidates_with_and_without_a_headline_estimate_can_share_one_backtest(cfg, data):
    """A point model must not inherit the empty 'estimate' column of an interval model."""
    class WithEstimate:
        name, has_interval = "with_estimate", True

        def fit(self, train, calibration):
            return None

        def predict(self, frame):
            p50 = np.full(len(frame), 60.0)
            return pd.DataFrame({"p10": p50 - 10, "p50": p50, "p90": p50 + 10, "estimate": p50 + 2},
                                index=frame.index)

    report = run_backtest({"point": lambda: PhysicsBaselineCandidate(), "with_estimate": WithEstimate},
                          data, cfg, first_month=6, last_month=8, include_legacy=False)
    for name in ("point", "with_estimate"):
        assert np.isfinite(report.pooled[name]["mae"])
        assert np.isfinite(report.periods[name]["drift"]["mae"])
    assert "mae_p50" in report.pooled["with_estimate"] and "mae_p50" not in report.pooled["point"]


def test_decision_backtest_never_reads_the_final_month(cfg, data, monkeypatch):
    seen = {}

    def spy(factories, frame, config, **kwargs):
        seen.update(kwargs)
        return "report"

    monkeypatch.setattr(backtest_module, "run_backtest", spy)
    assert decision_backtest({}, data, cfg) == "report"
    assert seen["last_month"] == cfg["evaluation"]["select_until_month"] == 7
    assert seen["include_legacy"] is False             # the legacy test rows fall in the final month


@pytest.mark.parametrize("month", [8, 9, 12])
def test_protocol_error_on_final_month(cfg, data, month):
    with pytest.raises(ProtocolError, match="reserved for the final test"):
        decision_backtest({}, data, cfg, last_month=month)


def test_decision_backtest_really_scores_no_august_rows(cfg, data):
    report = decision_backtest({"base": lambda: PhysicsBaselineCandidate("simple", 12.5)}, data, cfg)
    months = pd.to_datetime(report.predictions["date"]).dt.month
    assert months.max() == 7 and set(report.windows["window"]) == {f"2026-0{m}" for m in (4, 5, 6, 7)}
    assert LEGACY_WINDOW not in set(report.predictions["window"])


def test_window_order_is_asserted(data):
    prepared = prepare_frame(data)
    good = month_windows(prepared, 5, 5)[0]
    assert_window_order(prepared, good)                                          # fine
    swapped = Window("bad", good.train, good.test, good.calibration)             # test before calibration
    with pytest.raises(ProtocolError, match="time order"):
        assert_window_order(prepared, swapped)
    overlap = Window("overlap", good.train, good.calibration, good.calibration)
    with pytest.raises(ProtocolError, match="overlap"):
        assert_window_order(prepared, overlap)


def test_window_order_allows_a_shared_boundary_day_only_when_asked():
    """The legacy window cuts a file by rows, so the last calibration row and the first test row can share a day."""
    dates = pd.to_datetime(["2026-01-01"] * 3 + ["2026-01-02"] * 3 + ["2026-01-03"] * 3)
    frame = pd.DataFrame({"_date": dates})
    window = Window("tie", frame.index[:3], frame.index[3:5], frame.index[5:])      # day 2 is shared
    assert frame.loc[window.calibration, "_date"].max() == frame.loc[window.test, "_date"].min()
    with pytest.raises(ProtocolError, match="time order"):
        assert_window_order(frame, window)
    assert_window_order(frame, window, strict=False)                                # no error
    train_overlap = Window("bad", frame.index[:4], frame.index[3:5], frame.index[5:])
    with pytest.raises(ProtocolError, match="overlap"):
        assert_window_order(frame, train_overlap, strict=False)


def test_window_names_follow_the_data_year():
    frame = make_synthetic_frame(n=400, seed=2, months=8)
    frame["date"] = frame["date"].str.replace("2026", "2025")
    assert all(w.name.startswith("2025-") for w in month_windows(prepare_frame(frame), 4, 6))
