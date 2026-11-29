"""build_panel on a 6-row frame whose every number is worked out by hand (see the comments)."""

import copy
import math

import numpy as np
import pandas as pd
import pytest

from opd.lab.config import load_lab_config
from opd.lab.panel import PANEL_KEYS, SURE_NOTE, build_panel, frame_hash, run_id, table_csv, with_run

CFG = load_lab_config()

# actual, estimate -> error (estimate - actual):  20,22 +2 | 50,44 -6 | 60,75 +15 | 100,95 -5 | 80,100 +20 | 10,10 0
ROWS = [
    ("R1", "2026-01-10", "Old Wing", "General", 20, 22),
    ("R2", "2026-01-10", "Old Wing", "General", 50, 44),
    ("R3", "2026-01-11", "Old Wing", "Orthopaedics", 60, 75),
    ("R4", "2026-01-11", "New Wing", "General", 100, 95),
    ("R5", "2026-01-12", "New Wing", "General", 80, 100),
    ("R6", "2026-01-12", "New Wing", "Paediatrics", 10, 10),
]


def make_frame(source: str = "unit_test") -> pd.DataFrame:
    frame = pd.DataFrame(ROWS, columns=["record_id", "date", "wing", "department", "actual", "estimate"])
    frame["patients_ahead"] = [10, 20, 30, 40, 50, 5]
    frame["p50"] = frame["estimate"] + 1.0
    frame["p10"] = frame["estimate"] - 10.0
    frame["p90"] = frame["estimate"] + 10.0
    frame["source"] = source
    return frame


def make_reference(source: str = "unit_test") -> pd.DataFrame:
    """100 earlier Old Wing/General rows and 30 Old Wing/Orthopaedics rows; nothing for New Wing."""
    rows = [("Old Wing", "General")] * 100 + [("Old Wing", "Orthopaedics")] * 30
    reference = pd.DataFrame(rows, columns=["wing", "department"])
    reference["date"] = "2026-01-01"
    reference["source"] = source
    return reference


@pytest.fixture()
def panel():
    return build_panel(make_frame(), source="unit_test", label="test label", reference=make_reference())


def test_panel_has_exactly_the_documented_keys(panel):
    assert tuple(panel) == PANEL_KEYS
    assert panel["label"] == "test label" and panel["source"] == "unit_test" and panel["n"] == 6
    assert panel["latency"] is None and panel["drift"] is None and panel["champion"] is None and panel["run"] is None


def test_regression_numbers(panel):
    r = panel["regression"]
    assert r["n"] == 6
    assert r["mae"] == pytest.approx(8.0)                              # (2+6+15+5+20+0)/6
    assert r["median_abs_error"] == pytest.approx(5.5)                 # sorted 0,2,5,6,15,20
    assert r["rmse"] == pytest.approx(math.sqrt(690 / 6))              # squares 4+36+225+25+400+0 = 690
    assert r["bias"] == pytest.approx(26 / 6)                          # +2-6+15-5+20+0 = 26: predicted above actual
    assert r["within_5"] == pytest.approx(3 / 6)                       # 2, 5, 0 (5 counts)
    assert r["within_10"] == pytest.approx(4 / 6)                      # adds 6
    sst = sum((a - 320 / 6) ** 2 for a in (20, 50, 60, 100, 80, 10))   # mean actual 53.33
    assert r["r2"] == pytest.approx(1 - 690 / sst)
    assert r["mae_p50"] == pytest.approx(50 / 6)                       # p50 = estimate + 1: 3, 5, 16, 4, 21, 1
    from sklearn.metrics import mean_absolute_error, r2_score

    assert r["mae"] == pytest.approx(mean_absolute_error([20, 50, 60, 100, 80, 10], [22, 44, 75, 95, 100, 10]))
    assert r["r2"] == pytest.approx(r2_score([20, 50, 60, 100, 80, 10], [22, 44, 75, 95, 100, 10]))


def test_classification_matrix_and_per_class(panel):
    c = panel["classification"]
    assert c["classes"] == ["Low", "Moderate", "High"]
    # actual Low: 20->L, 10->L | actual Moderate: 50->L, 60->M, 80->H | actual High: 100->H
    assert c["confusion_matrix"] == [[2, 0, 0], [1, 1, 1], [0, 0, 1]]
    low, moderate, high = c["per_class"]
    assert (low["precision"], low["recall"], low["f1"], low["support"]) == (
        pytest.approx(2 / 3), pytest.approx(1.0), pytest.approx(0.8), 2)
    assert (moderate["precision"], moderate["recall"], moderate["f1"], moderate["support"]) == (
        pytest.approx(1.0), pytest.approx(1 / 3), pytest.approx(0.5), 3)
    assert (high["precision"], high["recall"], high["f1"], high["support"]) == (
        pytest.approx(0.5), pytest.approx(1.0), pytest.approx(2 / 3), 1)
    assert c["macro_precision"] == pytest.approx((2 / 3 + 1 + 0.5) / 3)
    assert c["macro_recall"] == pytest.approx((1 + 1 / 3 + 1) / 3)
    assert c["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert c["accuracy"] == pytest.approx(4 / 6)
    from sklearn.metrics import confusion_matrix

    assert c["confusion_matrix"] == confusion_matrix([0, 1, 1, 2, 1, 0], [0, 0, 1, 2, 2, 0]).tolist()


def test_busy_and_quick_reports(panel):
    busy, quick = panel["classification"]["busy"], panel["classification"]["quick"]
    # busy = >= 90: actual only R4 (100); predicted R4 (95) and R5 (100)
    assert (busy["tp"], busy["fp"], busy["fn"], busy["tn"]) == (1, 1, 0, 4)
    assert (busy["precision"], busy["recall"], busy["f1"]) == (pytest.approx(0.5), pytest.approx(1.0), pytest.approx(2 / 3))
    assert busy["threshold_min"] == 90
    # quick = <= 15: actual only R6 (10); predicted only R6 (10)
    assert (quick["tp"], quick["fp"], quick["fn"], quick["tn"]) == (1, 0, 0, 5)
    assert (quick["precision"], quick["recall"], quick["f1"]) == (1.0, 1.0, 1.0)
    assert quick["threshold_min"] == 15


def test_sure_unsure_wrong_counts_including_the_exact_boundaries(panel):
    s = panel["sure_unsure_wrong"]
    assert s["note"] == SURE_NOTE and "NOT a confidence score" in s["note"]
    # |error|: 2 sure | 6 unsure | 15 unsure (exactly 15) | 5 sure (exactly 5) | 20 wrong | 0 sure
    o = s["overall"]
    assert (o["n"], o["sure"], o["unsure"], o["wrong"]) == (6, 3, 2, 1)
    assert (o["sure_share"], o["unsure_share"], o["wrong_share"]) == (
        pytest.approx(0.5), pytest.approx(2 / 6), pytest.approx(1 / 6))
    level = s["by_actual_level"]
    assert [(level[k]["sure"], level[k]["unsure"], level[k]["wrong"]) for k in ("Low", "Moderate", "High")] == [
        (2, 0, 0), (0, 2, 1), (1, 0, 0)]


def test_just_over_the_boundaries_moves_to_the_next_band():
    frame = make_frame().iloc[:2].copy()
    frame["actual"] = [20.0, 20.0]
    frame["estimate"] = [25.1, 35.1]                                # errors 5.1 (unsure) and 15.1 (wrong)
    o = build_panel(frame, source="unit_test", label="x")["sure_unsure_wrong"]["overall"]
    assert (o["sure"], o["unsure"], o["wrong"]) == (0, 1, 1)


def test_sure_unsure_wrong_by_history_segment(panel):
    seg = panel["sure_unsure_wrong"]["by_history_segment"]
    # Old Wing has 130 reference rows before every row: known. New Wing has 0-1 earlier rows (< 30): new.
    assert (seg["known_wing"]["n"], seg["known_wing"]["sure"], seg["known_wing"]["unsure"]) == (3, 1, 2)      # R1 sure, R2 and R3 unsure
    assert (seg["new_wing"]["n"], seg["new_wing"]["sure"], seg["new_wing"]["wrong"]) == (3, 2, 1)


def test_sure_unsure_wrong_by_evidence_strength(panel):
    ev = panel["sure_unsure_wrong"]["by_evidence_strength"]
    # Old/General 100 earlier rows -> strong (R1, R2); Old/Orthopaedics 30 -> medium (R3); the rest 0 -> weak
    assert (ev["strong"]["n"], ev["strong"]["sure"], ev["strong"]["unsure"]) == (2, 1, 1)
    assert (ev["medium"]["n"], ev["medium"]["unsure"]) == (1, 1)
    assert (ev["weak"]["n"], ev["weak"]["sure"], ev["weak"]["wrong"]) == (3, 2, 1)


def test_evidence_boundaries_99_is_medium_and_29_is_weak():
    reference = pd.DataFrame([("Old Wing", "General")] * 99 + [("Old Wing", "Orthopaedics")] * 29,
                             columns=["wing", "department"])
    reference["date"], reference["source"] = "2026-01-01", "unit_test"
    ev = build_panel(make_frame(), source="unit_test", label="x", reference=reference)["sure_unsure_wrong"][
        "by_evidence_strength"]
    assert (ev["strong"]["n"], ev["medium"]["n"]) == (0, 2)     # R1, R2 have 99 -> medium; R3 has 29 -> weak
    assert ev["weak"]["n"] == 4


def test_a_reference_row_on_or_after_the_first_date_is_not_evidence():
    reference = make_reference()
    reference["date"] = "2026-01-10"                                # same day as the first row: not BEFORE it
    ev = build_panel(make_frame(), source="unit_test", label="x", reference=reference)["sure_unsure_wrong"][
        "by_evidence_strength"]
    assert ev["weak"]["n"] == 6


def test_a_row_in_both_the_reference_and_the_frame_counts_once():
    frame = make_frame()
    reference = frame.loc[frame["wing"] == "New Wing", ["record_id", "date", "wing", "department", "source"]]
    cfg = copy.deepcopy(CFG)
    cfg["history"]["known_min_outcomes"] = 2
    # Old Wing: R1, R2 see 0 earlier rows (new); R3 sees R1, R2 (2: known). New Wing: R4 sees 0; R5 and R6 see R4 only.
    # Counting R4 twice (once from the reference, once from the frame) would make R5 and R6 known: it must not.
    seg = build_panel(frame, source="unit_test", label="x", reference=reference, cfg=cfg)["sure_unsure_wrong"][
        "by_history_segment"]
    assert (seg["known_wing"]["n"], seg["new_wing"]["n"]) == (1, 5)


def test_worst_misses_are_sorted_by_absolute_error(panel):
    worst = panel["worst_misses"]
    assert [w["record_id"] for w in worst] == ["R5", "R3", "R2", "R4", "R1", "R6"]
    assert worst[0] == {"record_id": "R5", "date": "2026-01-12", "wing": "New Wing", "department": "General",
                        "patients_ahead": 50, "actual": 80, "estimate": 100, "error": 20}


def test_charts_table_and_coverage(panel):
    daily = panel["charts"]["daily"]
    assert [(d["date"], d["actual"], d["predicted"], d["n"]) for d in daily] == [
        ("2026-01-10", 35.0, 33.0, 2), ("2026-01-11", 80.0, 85.0, 2), ("2026-01-12", 45.0, 55.0, 2)]
    assert len(panel["charts"]["scatter"]) == 6
    assert panel["charts"]["scatter"][0] == {"actual": 20, "estimate": 22, "wing": "Old Wing"}
    table = panel["table"]
    assert table["truncated"] is False and len(table["rows"]) == 6
    assert table["columns"][-2:] == ["error", "band"] and [row[-1] for row in table["rows"]] == [
        "sure", "unsure", "unsure", "sure", "wrong", "sure"]
    # |error| <= 10 for R1, R2, R4, R6 -> 4 of 6 inside [estimate - 10, estimate + 10]
    assert panel["coverage"]["coverage_80"] == pytest.approx(4 / 6) and panel["coverage"]["mean_width_min"] == 20
    assert table_csv(panel).splitlines()[0].startswith("record_id,date,wing")


def test_scatter_and_table_are_capped_deterministically():
    n = 1200
    frame = pd.DataFrame({"date": "2026-02-01", "actual": np.arange(n, dtype=float), "estimate": np.arange(n) + 1.0,
                          "wing": "Old Wing", "department": "General", "patients_ahead": 5, "source": "unit_test"})
    one = build_panel(frame, source="unit_test", label="x")
    two = build_panel(frame, source="unit_test", label="x")
    assert len(one["charts"]["scatter"]) == 500 and one["charts"]["scatter_total"] == n
    assert one["charts"]["scatter"] == two["charts"]["scatter"]
    assert one["charts"]["scatter"][0]["actual"] == 0 and one["charts"]["scatter"][-1]["actual"] == n - 1
    assert one["table"]["truncated"] is True and len(one["table"]["rows"]) == 1000 and one["table"]["total_rows"] == n
    assert one["table"]["columns"][0] == "record_id" and one["table"]["rows"][0][0] == "row1"   # no id column: row numbers
    small = copy.deepcopy(CFG)
    small["limits"]["table_max"] = 5
    assert len(build_panel(frame, source="unit_test", label="x", cfg=small)["table"]["rows"]) == 5


def test_refuses_mixed_or_mismatched_sources():
    mixed = make_frame()
    mixed.loc[0, "source"] = "other"
    with pytest.raises(ValueError, match="mixes sources"):
        build_panel(mixed, source="unit_test", label="x")
    with pytest.raises(ValueError, match="never mixed"):
        build_panel(make_frame("project_history"), source="synthetic_lab", label="x")
    with pytest.raises(ValueError, match="reference"):
        build_panel(make_frame(), source="unit_test", label="x", reference=make_reference("synthetic_lab"))


def test_missing_column_and_nan_are_refused():
    with pytest.raises(ValueError, match="missing column"):
        build_panel(make_frame().drop(columns=["estimate"]), source="unit_test", label="x")
    nan = make_frame()
    nan.loc[1, "estimate"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        build_panel(nan, source="unit_test", label="x")


def test_empty_frame_does_not_crash():
    empty = make_frame().iloc[0:0]
    panel = build_panel(empty, source="unit_test", label="x", reference=make_reference())
    assert panel["n"] == 0 and "n too small" in panel["regression"]["note"] and panel["regression"]["mae"] is None
    assert panel["classification"]["confusion_matrix"] == [[0] * 3] * 3 and panel["classification"]["accuracy"] is None
    assert panel["sure_unsure_wrong"]["overall"]["n"] == 0 and panel["sure_unsure_wrong"]["overall"]["sure_share"] is None
    assert panel["worst_misses"] == [] and panel["charts"]["daily"] == [] and panel["table"]["rows"] == []
    assert panel["coverage"] is None


def test_single_row_frame_does_not_crash():
    panel = build_panel(make_frame().iloc[:1], source="unit_test", label="x")
    assert panel["n"] == 1 and "n too small" in panel["regression"]["note"]
    assert panel["regression"]["mae"] is None and panel["regression"]["r2"] is None
    assert panel["classification"]["confusion_matrix"][0] == [1, 0, 0]
    assert panel["sure_unsure_wrong"]["overall"]["sure"] == 1 and len(panel["worst_misses"]) == 1


def test_run_id_is_stable_12_hex_and_depends_on_every_input():
    base = run_id({"a": 1, "b": 2}, 7, "v1", "abc")
    assert base == run_id({"b": 2, "a": 1}, 7, "v1", "abc")          # key order does not matter
    assert len(base) == 12 and int(base, 16) >= 0
    assert len({base, run_id({"a": 1, "b": 3}, 7, "v1", "abc"), run_id({"a": 1, "b": 2}, 8, "v1", "abc"),
                run_id({"a": 1, "b": 2}, 7, "v2", "abc"), run_id({"a": 1, "b": 2}, 7, "v1", "abd")}) == 5
    panel = with_run(build_panel(make_frame(), source="unit_test", label="x"), {"a": 1}, 7, "v1", frame_hash(make_frame()))
    assert panel["run"]["run_id"] == run_id({"a": 1}, 7, "v1", frame_hash(make_frame()))
    assert set(panel["run"]) == {"run_id", "params", "seed", "model_version", "data_hash"}
