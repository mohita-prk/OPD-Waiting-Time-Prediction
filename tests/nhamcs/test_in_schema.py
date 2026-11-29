"""NHAMCS in the OPD schema: the leakage guarantees, the proxies, validation/cleaning handling, the control-experiment
machinery and the end-to-end wiring.

Most tests use a tiny hand-made frame (no CDC files needed, so they run everywhere and count toward coverage). The
tests at the bottom use the real file and skip when it is not on this machine.
"""

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from opd.cli import nhamcs_in_schema as cli
from opd.data import nhamcs
from opd.data import nhamcs_schema as ns
from opd.data.schema import CATEGORIES, HARD_RANGES, TARGET
from opd.data.validation import validate_frame


def tiny_visits(n_hospitals: int = 12, per_hospital: int = 20, seed: int = 0) -> pd.DataFrame:
    """A hand-made frame with the columns of ``nhamcs.load_visits``: 240 visits, 12 hospitals, a 1440 and a 700 wait."""
    rng = np.random.default_rng(seed)
    hospital = np.repeat(np.arange(100, 100 + 3 * n_hospitals, 3), per_hospital)
    n = len(hospital)
    wait = np.round(rng.gamma(1.2, 25.0, n)).astype(int)
    wait[0], wait[1], wait[2], wait[3] = 1440, 700, 0, 250
    hour = rng.integers(0, 24, n)
    return pd.DataFrame({
        "record_id": [f"N{i:06d}" for i in range(1, n + 1)], "hospital": pd.array(hospital, dtype="Int64"),
        "region": rng.integers(1, 5, n), "metro": rng.integers(1, 3, n), "month": rng.integers(1, 13, n),
        "weekday": rng.integers(1, 8, n), "arrival_hour": hour, "arrival_minute_of_day": hour * 60,
        "age": rng.integers(0, 90, n), "sex": rng.integers(1, 3, n),
        "ambulance": rng.choice([1.0, 2.0, np.nan], n), "triage": rng.choice([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, np.nan], n),
        "injury": rng.choice([0.0, 1.0, 2.0, np.nan], n), "weight": rng.uniform(100, 5000, n), TARGET: wait})


@pytest.fixture(scope="module")
def visits():
    return tiny_visits()


@pytest.fixture(scope="module")
def frame(visits):
    return ns.build_in_schema(visits)


@pytest.fixture(scope="module")
def cleaned(frame):
    return cli.step_clean(frame, cli.load_settings())[0]


# ---- leakage guarantees ----------------------------------------------------------------------------------------
def test_the_generator_signature_has_no_target_parameter():
    names = set(inspect.signature(ns.generate_synthetic_columns).parameters)
    assert names == {"covariates", "seed", "ranges"}
    assert not ns.generator_accepts_target()
    assert TARGET not in ns.ALLOWED_INPUTS and "weight" not in ns.ALLOWED_INPUTS


@pytest.mark.parametrize("forbidden", [TARGET, "weight", "hospital_mean_wait", "los"])
def test_the_generator_refuses_a_frame_with_any_column_it_may_not_read(visits, forbidden):
    cov = visits[list(ns.ALLOWED_INPUTS)].assign(**{forbidden: 1.0})
    with pytest.raises(ValueError, match="refuses"):
        ns.generate_synthetic_columns(cov)
    with pytest.raises(ValueError, match="missing"):
        ns.generate_synthetic_columns(visits[list(ns.ALLOWED_INPUTS)].drop(columns=["triage"]))
    assert cli.rejects_wait_column(visits)


def test_shuffling_the_wait_leaves_every_generated_column_bit_identical(visits):
    result = cli.permutation_test(visits, ns.GENERATOR_SEED, shuffles=3)
    assert result["all_bit_identical"]
    assert all(run["share_of_waits_moved"] > 0.5 for run in result["runs"])        # the shuffle really moved the waits


def test_setting_every_wait_to_a_constant_or_a_huge_value_changes_nothing_either(visits, frame):
    for value in (0, 99999):
        other = ns.build_in_schema(visits.assign(**{TARGET: value}))
        for column in (*ns.SYNTHETIC_COLUMNS, *ns.PROXY_COLUMNS):
            assert ns.column_bytes(other[column]) == ns.column_bytes(frame[column])


def test_the_columns_are_deterministic_and_the_seed_changes_them(visits, frame):
    again = ns.build_in_schema(visits)
    pd.testing.assert_frame_equal(frame, again)
    other = ns.build_in_schema(visits, seed=ns.GENERATOR_SEED + 1)
    assert not other["patients_ahead"].equals(frame["patients_ahead"])


def test_a_hospitals_draw_depends_only_on_its_id_seed_and_stream():
    a = ns.hospital_draw(pd.Series([5, 7, 5]), 1, 0)
    b = ns.hospital_draw(pd.Series([7, 5, 9, 5]), 1, 0)
    assert a[0] == a[2] == b[1] == b[3] and a[1] == b[0]
    assert ns.hospital_draw(pd.Series([5]), 1, 1)[0] != a[0] and ns.hospital_draw(pd.Series([5]), 2, 0)[0] != a[0]
    for bad in (pd.Series([1, -1]), pd.Series([1, None], dtype="Int64")):
        with pytest.raises(ValueError, match="hospital ids"):
            ns.hospital_draw(bad, 1, 0)


def test_synthetic_columns_stay_inside_the_project_ranges_and_cover_them(frame):
    for column in ns.SYNTHETIC_COLUMNS:
        low, high = ns.DEFAULT_RANGES[column]
        assert frame[column].between(low, high).all()
        assert frame[column].max() - frame[column].min() > 0.5 * (high - low)
    for column in ("patients_ahead", "doctors_on_duty", "lab_tests_pending"):
        assert pd.api.types.is_integer_dtype(frame[column])
    low, high = HARD_RANGES["doctors_on_duty"]
    assert frame["doctors_on_duty"].between(low, high).all()


def test_the_synthetic_columns_use_real_covariates_only_through_the_documented_components(visits):
    """Raising the real hour into the afternoon wave raises patients_ahead on average; nothing else is needed."""
    cov = visits[list(ns.ALLOWED_INPUTS)].copy()
    big = pd.concat([cov] * 40, ignore_index=True)
    afternoon, night = big.assign(arrival_hour=14), big.assign(arrival_hour=2)
    seed = 5
    assert (ns.generate_synthetic_columns(afternoon, seed)["patients_ahead"].mean()
            > ns.generate_synthetic_columns(night, seed)["patients_ahead"].mean())


# ---- proxies -----------------------------------------------------------------------------------------------------
def test_department_proxy_rules():
    age = pd.Series([5, 17, 18, 40, 40, 40, np.nan, np.nan])
    injury = pd.Series([1, 0, 1, 1, 0, 2, 1, np.nan])
    assert ns.department_proxy(age, injury).tolist() == ["Paediatrics", "Paediatrics", "Orthopaedics", "Orthopaedics",
                                                          "General", "General", "Orthopaedics", "General"]


def test_wing_proxy_is_the_documented_arbitrary_relabelling_and_rejects_unknown_regions():
    assert ns.wing_proxy(pd.Series([1, 2, 3, 4])).tolist() == ["Old Wing", "New Wing", "Annexe", "Old Wing"]
    with pytest.raises(ValueError, match="unknown region"):
        ns.wing_proxy(pd.Series([1, 9]))


def test_the_in_schema_frame_has_the_eight_inputs_the_target_and_the_source_label(frame, visits):
    assert list(frame.columns) == list(ns.OUTPUT_COLUMNS)
    assert (frame["source"] == "nhamcs2019_real_with_synthetic_columns").all()
    assert set(frame["department"]) <= set(CATEGORIES["department"]) and set(frame["wing"]) <= set(CATEGORIES["wing"])
    assert frame[TARGET].tolist() == visits[TARGET].tolist() and frame["arrival_hour"].tolist() == visits["arrival_hour"].tolist()
    assert frame["record_id"].is_unique


def test_every_column_has_a_provenance_label_and_the_metadata_lists_the_synthetic_ones(frame):
    kinds = {c: m["kind"] for c, m in ns.column_provenance().items()}
    assert set(kinds) == set(frame.columns)
    assert {c for c, k in kinds.items() if k == "SYNTHETIC"} == set(ns.SYNTHETIC_COLUMNS)
    assert {c for c, k in kinds.items() if k == "DERIVED_PROXY"} == set(ns.PROXY_COLUMNS)
    assert kinds["arrival_hour"] == "REAL" and kinds[TARGET] == "REAL"
    meta = ns.build_metadata(frame, seed=1, csv_sha256="abc")
    assert meta["synthetic_columns"] == list(ns.SYNTHETIC_COLUMNS) and meta["generator"]["target_in_signature"] is False
    assert "Indian outpatient" in meta["honesty"] and "no attempt to identify" in meta["use_terms"]
    assert meta["counts"]["department"] and json.dumps(meta)


# ---- validation and cleaning -------------------------------------------------------------------------------------
def test_the_default_wait_cap_rejects_real_waits_but_the_dataset_range_accepts_them(frame):
    default = validate_frame(frame, labelled=True, unique_ids=True)
    assert any(i.column == TARGET and i.rule == "out_of_range" for i in default)
    issues, report = ns.validate_in_schema(frame)
    assert issues == [] and report["waits_above_600"] == 2 and report["waits_above_200"] >= 3
    assert report["default_wait_out_of_range_rows"] >= 3 and report["wait_range_used"] == [0.0, 1440.0]
    assert HARD_RANGES[TARGET] == (0.5, 600)                                   # the project's limit is untouched


def test_the_dataset_range_still_catches_a_wait_beyond_a_day(frame):
    bad = frame.copy()
    bad.loc[0, TARGET] = 1500
    issues, _ = ns.validate_in_schema(bad)
    assert [(i.column, i.rule) for i in issues] == [(TARGET, "out_of_range")]


def test_the_typo_rule_would_change_real_waits_and_the_labelled_false_cleaning_leaves_them(frame):
    cleaned, report = cli.step_clean(frame, cli.load_settings())
    assert report["waits_the_typo_rule_would_wrongly_change"] == int((frame[TARGET] > 200).sum()) >= 3
    assert report["all_changed_rows_are_real_waits_above_threshold"]
    assert report["wait_unchanged_when_labelled_false"] and report["rows_unchanged_when_labelled_false"]
    assert report["largest_examples"][0]["original"] == 1440 and report["largest_examples"][0]["after_rule"] == 144
    assert cleaned[TARGET].tolist() == frame[TARGET].tolist()


# ---- statistics --------------------------------------------------------------------------------------------------
def test_spearman_block_bootstrap_brackets_a_real_correlation_and_is_near_zero_for_noise():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 20)
    x = rng.normal(size=600)
    related = ns.spearman_block_bootstrap(x, x + rng.normal(size=600), groups, reps=200, seed=1)
    assert related["ci_low"] < related["spearman"] < related["ci_high"] and related["spearman"] > 0.5
    noise = ns.spearman_block_bootstrap(x, rng.normal(size=600), groups, reps=200, seed=1)
    assert noise["ci_low"] < 0 < noise["ci_high"] and noise["n_hospitals"] == 30


def test_hospital_bootstrap_ci_and_verdicts():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(25), 20)
    boot = cli.HospitalBootstrap(groups, reps=500, seed=3)
    values = rng.normal(10, 2, 500)
    ci = boot.mean_ci(values)
    assert ci["ci_low"] < ci["value"] < ci["ci_high"] and boot.index.shape == (500, 25)
    same = boot.compare(values, values, 0.05)
    assert same["delta"] == 0 and same["verdict"] == "NO DETECTABLE DIFFERENCE"
    better = boot.compare(values * 0.5, values, 0.05)
    assert better["verdict"] == "BETTER" and better["relative_improvement"] == pytest.approx(0.5)
    assert boot.compare(values * 2, values, 0.05)["verdict"] == "WORSE"
    small_gain = boot.compare(values * 0.99, values, 0.05)                      # significant but under 5%: not BETTER
    assert small_gain["verdict"] == "NO DETECTABLE DIFFERENCE"


def test_row_losses_are_absolute_error_and_mean_pinball():
    q = pd.DataFrame({"p10": [1.0, 5.0], "p50": [2.0, 6.0], "p90": [3.0, 7.0]})
    losses = cli.row_losses(np.array([2.0, 10.0]), q)
    assert losses["mae"].tolist() == [0.0, 4.0]
    assert losses["pinball"][0] == pytest.approx((0.1 * 1 + 0 + 0.1 * 1) / 3) and losses["pinball"][1] > 0


def test_split_hospitals_is_by_hospital_and_deterministic(frame):
    a = cli.split_hospitals(frame["hospital"], {"train": 0.6, "calibration": 0.2, "test": 0.2}, 1)
    b = cli.split_hospitals(frame["hospital"], {"train": 0.6, "calibration": 0.2, "test": 0.2}, 1)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert sum(len(v) for v in a.values()) == frame["hospital"].nunique()
    assert not (set(a["train"]) & set(a["test"])) and not (set(a["train"]) & set(a["calibration"]))


# ---- the experiment machinery and the pipeline wiring, on the tiny frame -------------------------------------------
def test_the_control_experiment_runs_and_reports_ci_and_verdicts(cleaned):
    settings = cli.load_settings()
    settings["control"].update(bootstrap_reps=200, n_splits=3)
    result = cli.step_control(cleaned, settings, prereg={"found": False}, quiet=True)
    assert set(result["scores"]) == {"median|baseline", *(f"{m}|{s}" for m in ("ridge", "hgb", "hybrid") for s in ("real_only", "real_plus_synthetic"))}
    for metrics in result["synthetic_vs_real_only"].values():
        for c in metrics.values():
            assert c["verdict"] in {"BETTER", "WORSE", "NO DETECTABLE DIFFERENCE"} and c["ci_low"] <= c["ci_high"]
    assert result["design"]["hospitals"] == 12 and "CONTROL" in result["status"] and len(result["reading"]) == 6
    assert all(np.isfinite(s["mae"]["value"]) for s in result["scores"].values())
    assert result["scores"]["median|baseline"]["mae"]["value"] > 0


def test_the_hybrid_without_synthetic_columns_sees_only_constants_there(frame):
    out = cli._schema_inputs(frame, with_synthetic=False)
    for column, value in ns.NEUTRAL_VALUES.items():
        assert (out[column] == value).all()
    assert out["arrival_hour"].tolist() == frame["arrival_hour"].tolist()
    assert cli._schema_inputs(frame, with_synthetic=True)["patients_ahead"].tolist() == frame["patients_ahead"].tolist()


def test_end_to_end_fit_model_directory_and_serve_real_rows(cleaned, tmp_path):
    settings = cli.load_settings()
    result = cli.step_end_to_end(cleaned, settings, tmp_path, csv_sha256="f" * 64)
    assert result["pipeline"]["ready"] and result["pipeline"]["status"] == "ready" and result["pipeline"]["predictions_logged"] == 5
    assert {"manifest.json", "model.joblib", "fallback.joblib", "calibration_set.csv"} <= set(result["model"]["files"])
    assert len(result["requests"]) == 5
    for r in result["requests"]:
        assert r["range"]["low"] <= r["median"] <= r["range"]["high"] and r["estimate"] > 0 and r["model_kind"] == "hybrid"


def test_results_and_readme_are_written_from_json_only(cleaned, frame, visits, tmp_path):
    settings = cli.load_settings()
    cli.write_json(tmp_path / "leakage.json", cli.step_leakage(visits, frame, {**settings, "leakage": {**settings["leakage"], "spearman_reps": 50, "null_seeds": 5}}))
    cli.write_json(tmp_path / "validation.json", cli.step_validate(frame, settings))
    cli.write_json(tmp_path / "cleaning.json", cli.step_clean(frame, settings)[1])
    text = cli.write_readme(tmp_path).read_text(encoding="utf-8")
    assert "bit-identical" in text and "Validation" in text and "Cleaning" in text and "Nothing here describes an Indian" in text
    assert "Control experiment" not in text                                      # no control JSON was written
    leakage = json.loads((tmp_path / "leakage.json").read_text(encoding="utf-8"))
    assert leakage["guarantees"]["permutation_test"]["all_bit_identical"] and leakage["guarantees"]["target_in_signature"] is False
    assert set(leakage["spearman_with_wait"]) == set(ns.SYNTHETIC_COLUMNS)


def test_the_preregistration_block_is_found_and_hashed():
    record = cli.prereg_record(cli.load_settings())
    assert record["found"] and len(record["sha256"]) == 64 and "no detectable gain" in record["text"]
    assert not cli.prereg_record({"paths": {"preregistration": "docs/does_not_exist.md"}})["found"]


# ---- with the real CDC file (skipped when it is not on this machine) ---------------------------------------------
needs_cdc = pytest.mark.skipif(not nhamcs.available(), reason="NHAMCS 2019 files not found (see src/opd/data/nhamcs.py)")


@pytest.fixture(scope="module")
def real_visits():
    return nhamcs.load_visits()


@needs_cdc
def test_real_file_builds_16369_rows_in_our_schema_and_passes_validation_with_the_dataset_range(real_visits):
    real = ns.build_in_schema(real_visits)
    assert len(real) == 16_369 and real["hospital"].nunique() == 195
    issues, report = ns.validate_in_schema(real)
    assert issues == [] and report["waits_above_600"] == 52 and report["waits_above_200"] == 509 and report["waits_equal_0"] == 717
    assert report["default_wait_out_of_range_rows"] >= 52


@needs_cdc
def test_real_file_permutation_test_and_wait_refusal(real_visits):
    assert cli.permutation_test(real_visits, ns.GENERATOR_SEED, shuffles=2)["all_bit_identical"]
    assert cli.rejects_wait_column(real_visits)


@needs_cdc
def test_real_file_synthetic_correlations_with_the_wait_are_small_and_within_what_other_seeds_give(real_visits):
    real = ns.build_in_schema(real_visits)
    wait = real[TARGET].to_numpy(dtype=float)
    covariates = real_visits[list(ns.ALLOWED_INPUTS)]
    for column in ns.SYNTHETIC_COLUMNS:
        rho = [ns.spearman(ns.generate_synthetic_columns(covariates, s)[column].to_numpy(), wait) for s in range(1, 13)]
        assert max(abs(r) for r in rho) < 0.3                                    # no seed produces a strong link
        assert abs(ns.spearman(real[column].to_numpy(), wait)) < 0.3


@needs_cdc
def test_real_file_the_committed_csv_is_what_the_code_builds(real_visits, tmp_path):
    committed = cli.project_root() / "data" / "nhamcs_in_schema" / cli.CSV_NAME
    if not committed.is_file():
        pytest.skip("data/nhamcs_in_schema has not been generated yet")
    cli.step_data(real_visits, cli.load_settings(), tmp_path)
    assert (tmp_path / cli.CSV_NAME).read_bytes() == committed.read_bytes()
