"""The lab's random-data generator: deterministic, same schema as the project's generator, bounded, with warnings."""

import pandas as pd
import pytest

from opd.data.schema import TARGET
from opd.data.synthetic import generate_clean
from opd.lab.config import load_lab_config
from opd.lab.generate import advanced_fixed_values, collect_warnings, generate, validate_controls

LAB = load_lab_config()


def test_same_controls_and_seed_give_an_identical_frame():
    one, warnings_one = generate({"rows": 120, "seed": 5})
    two, warnings_two = generate({"rows": 120, "seed": 5})
    pd.testing.assert_frame_equal(one, two)
    assert warnings_one == warnings_two
    other, _ = generate({"rows": 120, "seed": 6})
    assert not one[TARGET].equals(other[TARGET])


def test_seed_argument_overrides_the_control():
    by_argument, _ = generate({"rows": 80, "seed": 1}, seed=9)
    by_control, _ = generate({"rows": 80, "seed": 9})
    pd.testing.assert_frame_equal(by_argument, by_control)


def test_columns_and_dtypes_equal_the_projects_generator():
    frame, _ = generate({})
    clean = generate_clean()
    assert list(frame.columns) == list(clean.columns)
    assert frame.dtypes.to_dict() == clean.dtypes.to_dict()
    assert TARGET in frame.columns and set(frame["source"]) == {"synthetic_lab"}
    assert frame["record_id"].is_unique and frame["date"].is_monotonic_increasing
    assert len(frame) == LAB["controls"]["rows"]["default"]


def test_controls_shape_the_data():
    frame, _ = generate({"rows": 500, "surge_share": 0, "avg_queue": 60, "doctors_mean": 7, "avg_consult": 10, "wings": 2})
    assert set(frame["wing"]) == {"Old Wing", "Annexe"}                       # the first two wings only
    assert frame["patients_ahead"].between(20, 100).all() and frame["patients_ahead"].mean() == pytest.approx(60, abs=5)
    assert frame["doctors_on_duty"].between(3, 10).all() and frame["doctors_on_duty"].mean() == pytest.approx(6.5, abs=0.7)
    assert frame["avg_consult_min"].between(4, 18).all() and frame["avg_consult_min"].mean() == pytest.approx(10, abs=0.8)
    assert frame["date"].nunique() <= LAB["limits"]["days_max"]


def test_surge_share_changes_the_mean_wait():
    calm, _ = generate({"surge_share": 0.0, "rows": 600})
    surge, _ = generate({"surge_share": 0.5, "rows": 600})
    assert surge[TARGET].mean() > calm[TARGET].mean() + 10                   # the surge regime is much slower
    assert (surge["patients_ahead"] > 80).sum() > 0 and (calm["patients_ahead"] > 80).sum() == 0


@pytest.mark.parametrize("change, text", [
    ({"rows": 49}, "Number of patients"), ({"rows": 1001}, "between 50 and 1000"),
    ({"avg_queue": 4}, "Average patients ahead"), ({"avg_queue": 121}, "between 5 and 120"),
    ({"noise_sd": 0.9}, "Noise"), ({"noise_sd": 30.1}, "between 1 and 30"),
    ({"surge_share": -0.01}, "Surge share"), ({"surge_share": 0.51}, "between 0.0 and 0.5"),
    ({"doctors_mean": 0}, "Staffing level"), ({"doctors_mean": 11}, "between 1 and 10"),
    ({"wings": 0}, "Number of wings"), ({"wings": 4}, "between 1 and 3"),
    ({"avg_consult": 3.9}, "Average consult time"), ({"avg_consult": 20.1}, "between 4 and 20"),
    ({"seed": -1}, "Seed"),
    ({"rows": 100.5}, "whole number"), ({"rows": "100"}, "must be a number"), ({"rows": True}, "must be a number"),
    ({"rows": float("nan")}, "must be a number"), ({"unknown": 1}, "unknown control"),
])
def test_out_of_bounds_or_malformed_controls_raise_a_readable_error(change, text):
    with pytest.raises(ValueError, match=text):
        generate(change)


def test_bounds_themselves_are_accepted_and_defaults_fill_in():
    low = validate_controls({"rows": 50, "avg_queue": 5, "noise_sd": 1, "surge_share": 0, "doctors_mean": 1, "wings": 1,
                             "avg_consult": 4, "seed": 0})
    high = validate_controls({"rows": 1000, "avg_queue": 120, "noise_sd": 30, "surge_share": 0.5, "doctors_mean": 10,
                              "wings": 3, "avg_consult": 20, "seed": 2147483647})
    assert low["wings"] == 1 and high["rows"] == 1000
    defaults = validate_controls({})
    assert defaults == {name: spec["default"] for name, spec in LAB["controls"].items()}
    assert (defaults["avg_queue"], defaults["noise_sd"], defaults["surge_share"], defaults["doctors_mean"],
            defaults["wings"], defaults["avg_consult"], defaults["seed"]) == (40, 5.3, 0.1, 5, 3, 12, 20261129)
    generate(low)
    generate(high | {"rows": 60})


# ---------------------------------------------------------------------------------------------- warnings
def _frame(waits, departments=("General", "Orthopaedics", "Paediatrics")):
    n = len(waits)
    return pd.DataFrame({TARGET: waits, "department": [departments[i % len(departments)] for i in range(n)]})


def _notes(frame, **controls):
    return collect_warnings(frame, validate_controls(controls | {"rows": 300}), LAB, [5, 400])


def test_a_normal_run_has_no_warning():
    frame, warnings = generate({})
    assert warnings == []
    assert _notes(frame) == []


def test_warning_waits_at_the_floor():
    notes = _notes(_frame([5.0] * 100 + [60.0] * 150))                        # 40% of waits at the 5-minute floor
    assert len(notes) == 1 and "40%" in notes[0] and "floor" in notes[0]
    assert _notes(_frame([5.0] * 75 + [60.0] * 175)) == []                     # exactly 30% is not "more than 30%"


def test_warning_waits_at_the_ceiling():
    notes = _notes(_frame([400.0] * 80 + [60.0] * 170))
    assert len(notes) == 1 and "32%" in notes[0] and "ceiling" in notes[0]


def test_warning_short_average_queue():
    frame, warnings = generate({"avg_queue": 5, "doctors_mean": 10})
    assert any("average queue is under 10" in w for w in warnings)
    assert not any("above" in w for w in warnings)
    assert _notes(frame, avg_queue=10) == []                                    # exactly the threshold does not warn


def test_warning_queue_longer_than_the_training_range():
    _, warnings = generate({"avg_queue": 120})
    assert any("above 80 patients" in w for w in warnings)
    assert not any("above 80" in w for w in generate({"avg_queue": 80})[1])


def test_warning_too_few_rows():
    _, warnings = generate({"rows": 50})
    assert any("Only 50 rows" in w for w in warnings)
    notes = collect_warnings(_frame([60.0] * 199), validate_controls({}), LAB, [5, 400])
    assert any("Only 199 rows" in n for n in notes)
    assert not any("Only" in n for n in collect_warnings(_frame([60.0] * 201), validate_controls({}), LAB, [5, 400]))


def test_warning_one_wing_only():
    _, warnings = generate({"wings": 1, "rows": 300})
    assert [w for w in warnings if "One wing" in w]
    assert not any("One wing" in w for w in generate({"wings": 2})[1])


def test_warning_a_department_with_too_few_rows():
    departments = ["General"] * 10 + ["Orthopaedics"] * 100 + ["Paediatrics"] * 90    # General has 5% of 200 rows
    frame = pd.DataFrame({TARGET: [60.0] * 200, "department": departments})
    notes = collect_warnings(frame, validate_controls({}), LAB, [5, 400])
    assert len(notes) == 1 and "Department General has only 5%" in notes[0]
    frame["department"] = ["General"] * 20 + ["Orthopaedics"] * 100 + ["Paediatrics"] * 80   # exactly 10%: no warning
    assert not any("Department" in n for n in collect_warnings(frame, validate_controls({}), LAB, [5, 400]))


def test_advanced_section_echoes_the_fixed_values_from_the_synth_config():
    advanced = {item["key"]: item for item in advanced_fixed_values()}
    assert advanced["department_mix"]["value"] == {"Orthopaedics": 0.447, "Paediatrics": 0.364, "General": 0.189}
    assert advanced["baseline_coefficients"]["value"]["const"] == 25.76
    assert advanced["wait_clip_min"]["value"] == [5, 400] and advanced["arrival_hour"]["value"] == [8, 18]
