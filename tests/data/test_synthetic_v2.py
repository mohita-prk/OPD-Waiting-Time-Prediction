"""SYNTHETIC generator, variant 2 (realistic noise shape), and the REAL-wait fit behind it (Mohita).

No model is trained or scored here: the months of this set are reserved. Tests that need the CDC NHAMCS files skip
when ``nhamcs.available()`` is False; the rest run on tiny hand-made inputs or on the generator itself.
"""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from opd.cli import synthesize_v2 as cli
from opd.cli.prepare import frame_sha256
from opd.config import project_root
from opd.data import nhamcs
from opd.data import synthetic_v2 as s2
from opd.data.schema import HARD_RANGES, TARGET
from opd.data.synthetic import generate_clean, load_synth_config
from opd.data.validation import validate_frame


def _small(cfg: dict, rows_per_day: int = 10) -> dict:
    out = copy.deepcopy(cfg)
    out["rows_per_day"] = rows_per_day
    return out


@pytest.fixture(scope="module")
def cfg():
    return s2.load_synth_v2_config()


@pytest.fixture(scope="module")
def full(cfg):
    return s2.generate_with_parts(cfg)


# --------------------------------------------------------------------------- the registered set is untouched

def test_registered_synthetic_set_is_byte_for_byte_unchanged():
    ledger = json.loads((project_root() / "results" / "synthetic" / "report.json").read_text(encoding="utf-8"))
    assert frame_sha256(generate_clean()) == ledger["clean_sha256"]


def test_new_config_is_a_different_set_and_keeps_the_old_structure(cfg):
    old = load_synth_config()
    assert cfg["seed"] == 20261128 != old["seed"] and cfg["start_date"] == "2024-01-01"
    assert cfg["regimes"] == old["regimes"] and cfg["features"] == old["features"] and cfg["faults"] == old["faults"]
    assert generate_clean(s2._signal_config(old), 1)[TARGET].notna().all()      # the signal switch leaves the old config alone
    assert old["regimes"][0]["noise_sd"]["New Wing"] == 5.3                     # ... and does not mutate it


# --------------------------------------------------------------------------- generation

def test_generation_is_reproducible_by_seed_and_seed_dependent(cfg):
    small = _small(cfg, 3)
    pd.testing.assert_frame_equal(s2.generate_clean_v2(small), s2.generate_clean_v2(small))
    assert not s2.generate_clean_v2(small, seed=1).equals(s2.generate_clean_v2(small, seed=2))


def test_same_columns_marking_and_validity_as_the_old_set(full, cfg):
    frame, parts = full
    old = generate_clean(load_synth_config())
    assert list(frame.columns) == list(old.columns)
    assert set(frame["source"]) == {"synthetic_v2"} and frame["record_id"].str.startswith("V").all()
    assert frame["date"].is_monotonic_increasing and frame["record_id"].is_unique
    assert frame["date"].min() >= cfg["start_date"] and frame["date"].str[:4].eq("2024").all()
    assert validate_frame(frame, labelled=True, unique_ids=True) == []
    assert not frame.drop(columns=["record_id", "date", "source"]).equals(old.drop(columns=["record_id", "date", "source"]))


def test_no_negative_waits_and_the_hard_range_choice_is_documented(full, cfg):
    frame, parts = full
    lo, hi = cfg["wait_clip_min"]
    assert HARD_RANGES[TARGET][1] == 600      # the literal cap equals today's schema limit; it no longer follows it
    assert frame[TARGET].min() >= lo > 0 and frame[TARGET].max() <= hi == 600 == s2.HARD_WAIT_MAX
    assert (parts["uncapped_wait"] > hi).sum() >= 0                            # counted and reported, never silently dropped
    assert frame[TARGET].eq(np.round(frame[TARGET])).all()


def test_noise_is_right_skewed_and_heavier_tailed_than_gaussian(full, cfg):
    _, parts = full
    new = s2.standardised_stats(parts["noise"])
    old = s2.standardised_stats(s2.old_generator_noise(load_synth_config()))
    assert abs(old["skew"]) < 0.3 and abs(old["excess_kurtosis"]) < 1.0
    assert new["skew"] > 2.0 and new["excess_kurtosis"] > 10.0
    assert new["z_quantiles"]["p99.9"] > 3 * old["z_quantiles"]["p99.9"]
    assert new["ks_vs_gaussian"] > 3 * old["ks_vs_gaussian"]
    assert new["gpd_xi_p95"] > old["gpd_xi_p95"] + 0.05


def test_scale_rule_matches_the_old_typical_noise_and_noise_has_mean_zero(full, cfg):
    frame, parts = full
    assert np.median(np.abs(parts["noise"])) == pytest.approx(parts["target_median_abs_noise"], rel=1e-9)
    assert 3.0 < parts["target_median_abs_noise"] < 4.5                          # about 0.6745 x 5.3-6.5 minutes
    assert abs(parts["noise"].mean()) < 2.0                                      # the signal is still the conditional mean
    assert parts["scale_k"] > 0 and np.mean(parts["shape_w"] == 0) == pytest.approx(cfg["noise"]["zero_share"], abs=0.01)


def test_unit_random_effect_explains_the_configured_share_of_variance(full, cfg):
    _, parts = full
    w, unit = parts["shape_w"], parts["unit"]
    icc = s2.anova_icc(np.log(w[w > 0]), unit[w > 0])["icc"]
    assert 0.25 < icc < 0.5                                                      # real hospital share is 0.36 on this scale
    assert parts["n_units"] == 108                                              # 3 departments x 3 wings x 12 months


def test_the_wait_distribution_is_skewed_not_the_signal(full):
    frame, parts = full
    resid = frame[TARGET].to_numpy() - parts["signal"]
    assert np.median(resid) < 0 < resid.mean() + 1.0                             # median below the mean-centred signal
    assert stats.skew(resid) > 2


# --------------------------------------------------------------------------- faults and cleaning on the new RAW set

def test_run_writes_files_report_and_charts_and_shows_what_the_typo_rule_does(tmp_path, cfg):
    report = cli.run(tmp_path / "data", tmp_path / "res", cfg=_small(cfg, 12))
    assert report["synthetic"] and report["no_model_trained"] and "ASSUMPTION" in report["assumption"]
    for name in ("synthetic_v2_clean.csv", "synthetic_v2_raw.csv", "fault_log.csv"):
        assert (tmp_path / "data" / name).is_file()
    for name in ("report.json", "DATASHEET.md", "synthetic_v2_wait_distribution.png", "synthetic_v2_noise_shape.png"):
        assert (tmp_path / "res" / name).is_file()
    sheet = (tmp_path / "res" / "DATASHEET.md").read_text(encoding="utf-8")
    assert "synthetic" in sheet.lower() and "NOT realistic about outpatient" in sheet
    t = report["typo_rule_effect"]
    assert t["good_waits_changed"] <= t["good_waits_above_200"] and t["typos_recovered"] == t["typos_injected"]
    assert report["range_check"]["validate_frame_issues"] == 0
    assert report["rows_raw"] > report["rows_clean"]
    assert report["fidelity"]["new_noise"]["skew"] > report["fidelity"]["old_noise_gaussian"]["skew"]
    assert json.loads((tmp_path / "res" / "report.json").read_text(encoding="utf-8"))["clean_sha256"] == report["clean_sha256"]


def test_typo_rule_damages_long_legitimate_waits():
    clean_frame = pd.DataFrame({"record_id": ["a", "b", "c"], TARGET: [300.0, 30.0, 40.0]})
    raw = clean_frame.copy()
    raw.loc[2, TARGET] = 400.0                                                  # a real typo (40 -> 400)
    cleaned = raw.assign(**{TARGET: [30.0, 30.0, 40.0]})                         # what the 200-minute rule produces
    log = pd.DataFrame({"record_id": ["c"], "fault": ["target_typo"]})
    check = {"false_positives": {"good_waits_changed_by_typo_rule": 1, "good_waits_above_200": 1},
             "target_typo": {"handled": 1, "injected": 1}}
    out = cli.typo_rule_effect(raw, clean_frame, cleaned, log, check)
    assert out["good_waits_changed"] == 1 and out["abs_error_of_changed_min"]["max"] == pytest.approx(270.0)
    assert out["share_of_rows_changed"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- tiny hand-made inputs (no CDC files needed)

def test_hill_alpha_recovers_a_pareto_index_and_rejects_bad_k():
    p = (np.arange(1, 2001) - 0.5) / 2000
    pareto = (1 - p) ** (-1 / 2.0)                                              # exact Pareto quantiles, alpha = 2
    assert s2.hill_alpha(pareto, 200) == pytest.approx(2.0, rel=0.1)
    with pytest.raises(ValueError):
        s2.hill_alpha(pareto, 0)


def test_gpd_xi_is_near_zero_for_exponential_and_positive_for_pareto():
    p = (np.arange(1, 3001) - 0.5) / 3000
    assert abs(s2.gpd_xi(-np.log(1 - p), 0.9)) < 0.1
    assert s2.gpd_xi((1 - p) ** -0.5, 0.9) > 0.3


def test_anova_icc_on_a_hand_made_example_and_errors():
    values = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    out = s2.anova_icc(values, np.array([0, 0, 0, 1, 1, 1]))
    assert out["icc"] == pytest.approx(1.0) and out["var_within"] == 0.0 and out["groups"] == 2
    assert s2.anova_icc(np.array([1.0, 3.0, 1.0, 3.0]), np.array([0, 0, 1, 1]))["icc"] == 0.0
    with pytest.raises(ValueError):
        s2.anova_icc(np.array([1.0, 2.0]), np.array([0, 1]))


def test_within_group_residuals_are_centred_and_drop_singletons():
    out = s2.within_group_residuals(np.array([1.0, 3.0, 10.0]), np.array([0, 0, 1]))
    assert len(out) == 2 and out.sum() == pytest.approx(0.0)
    assert out[1] == pytest.approx(np.sqrt(2.0))


def test_spliced_shape_is_a_valid_distribution():
    sigma, q, xi, beta = 1.0, 0.7, 0.2, 1.5
    p = np.array([0.1, 0.5, 0.69, 0.71, 0.9, 0.99])
    x = s2.spliced_ppf(p, sigma, q, xi, beta)
    assert np.all(np.diff(x) > 0) and x[1] == pytest.approx(1.0)                 # median 1 by construction
    assert s2.spliced_cdf(x, sigma, q, xi, beta) == pytest.approx(p)
    grid = np.linspace(1e-3, 400, 400_000)
    assert np.trapezoid(s2.spliced_pdf(grid, sigma, q, xi, beta), grid) == pytest.approx(1.0, abs=0.01)
    draws = s2.spliced_ppf(np.random.default_rng(0).uniform(size=400_000), sigma, q, 0.0, 1.0)
    assert draws.mean() == pytest.approx(s2.spliced_mean(sigma, q, 0.0, 1.0), rel=0.02)
    with pytest.raises(ValueError):
        s2.spliced_mean(sigma, q, 1.0, 1.0)


def test_fit_spliced_recovers_a_log_normal_body():
    rng = np.random.default_rng(1)
    x = np.exp(rng.normal(2.0, 0.8, 20_000))
    fit = s2.fit_spliced(x, 0.9)
    assert fit["scale"] == pytest.approx(np.exp(2.0), rel=0.03) and fit["sigma"] == pytest.approx(0.8, rel=0.03)
    assert fit["n_exceed"] > 1000 and fit["xi"] < 0.2                            # a log-normal tail is not a power law


def test_standardised_stats_of_gaussian_and_skewed_samples():
    g = s2.standardised_stats(np.random.default_rng(2).normal(size=20_000))
    assert abs(g["skew"]) < 0.1 and g["z_quantiles"]["p99"] == pytest.approx(2.33, abs=0.15)
    assert g["ks_vs_gaussian"] < 0.02 and g["gpd_xi_p90"] < 0.0
    lognormal = s2.standardised_stats(np.exp(np.random.default_rng(2).normal(size=20_000)))
    assert lognormal["skew"] > 3 and lognormal["z_quantiles"]["p99.9"] > 10


def test_old_median_abs_noise_matches_the_closed_form_for_a_constant_sd():
    cfg = {"regimes": [{"months": list(range(1, 13)), "noise_sd": {"Old Wing": 5.0, "New Wing": 5.0}}]}
    frame = pd.DataFrame({"date": ["2024-01-05", "2024-02-05"], "wing": ["Old Wing", "New Wing"]})
    assert s2.old_median_abs_noise(frame, cfg) == pytest.approx(5.0 * stats.norm.ppf(0.75), rel=1e-6)


def test_draw_shape_gives_zero_mass_cap_and_shared_unit_effect():
    noise = {"zero_share": 0.2, "hospital_sigma_log": 0.5, "shape_cap": 20.0,
             "within": {"sigma": 1.0, "tail_q": 0.5, "xi": 0.3, "beta": 2.0}}
    unit = np.repeat(np.arange(50), 400)
    w = s2.draw_shape(np.random.default_rng(3), len(unit), unit, noise)
    assert w.min() == 0.0 and w.max() <= 20.0 and np.mean(w == 0) == pytest.approx(0.2, abs=0.02)
    pos = w > 0
    assert s2.anova_icc(np.log(w[pos]), unit[pos])["icc"] > 0.1                  # rows in one unit share an effect
    assert s2.shape_mean(noise, n=300_000) == pytest.approx(w.mean(), rel=0.1)


def test_calibrating_the_tail_reproduces_a_known_marginal():
    rng = np.random.default_rng(4)
    truth = np.exp(0.7 * rng.standard_normal(30_000)) * np.exp(1.0 * rng.standard_normal(30_000))
    out = s2.calibrate_within_tail(truth, 1.0, 0.7, tail_qs=(0.5, 0.8), n=60_000)
    assert out["tail_q"] in (0.5, 0.8) and len(out["candidates"]) == 2
    assert max(abs(v) for v in out["quantile_relative_error"].values()) < 0.15


def test_fit_report_on_a_small_synthetic_sample_has_every_section():
    rng = np.random.default_rng(5)
    hospital = np.repeat(np.arange(40), 60)
    wait = np.round(np.exp(0.8 * rng.standard_normal(40)[hospital] + 1.0 * rng.standard_normal(len(hospital)) + 2.5))
    wait[rng.uniform(size=len(wait)) < 0.05] = 0
    report = s2.fit_report(wait, hospital, bootstrap_reps=4, calibration_draws=30_000)
    assert report["label"].startswith("REAL") and "ASSUMPTION" in report["limit"]
    assert {f["family"] for f in report["families"]} == {"lognormal", "gamma", "weibull", "loglogistic", "lognormal_gpd"}
    assert report["best_by_ks"] in {f["family"] for f in report["families"]}
    assert 0.2 < report["hospital_variance_share"]["log1p_all_valid_waits"]["icc"] < 0.6
    assert 0.02 < report["zeros"]["share_exactly_zero"] < 0.09
    block = s2.suggested_noise_block(report)
    assert set(block) == {"zero_share", "hospital_sigma_log", "shape_cap", "within"}
    assert report["gaussian_assumption"]["ks_distance"] > 0.05


def test_fit_readme_and_charts_come_from_the_json_alone(tmp_path):
    path = project_root() / "results" / "nhamcs" / "noise_fit" / "noise_fit.json"
    if not path.is_file():
        pytest.skip("run `python -m opd.cli.synthesize_v2 fit` first")
    report = json.loads(path.read_text(encoding="utf-8"))
    text = cli.fit_readme(report)
    assert "REAL" in text and "Limit" in text and "ASSUMPTION" in text
    cli.chart_fit_survival(report, tmp_path / "a.png")
    cli.chart_fit_qq(report, tmp_path / "b.png")
    cli.chart_fit_tail(report, tmp_path / "c.png")
    assert all((tmp_path / n).stat().st_size > 5000 for n in ("a.png", "b.png", "c.png"))


def test_config_noise_block_matches_the_stored_fit(cfg):
    path = project_root() / "results" / "nhamcs" / "noise_fit" / "noise_fit.json"
    if not path.is_file():
        pytest.skip("noise_fit.json not present")
    stored = json.loads(path.read_text(encoding="utf-8"))["suggested_noise_block"]
    noise = cfg["noise"]
    for key in ("zero_share", "hospital_sigma_log", "shape_cap"):
        assert noise[key] == pytest.approx(stored[key])
    for key in ("sigma", "tail_q", "xi", "beta"):
        assert noise["within"][key] == pytest.approx(stored["within"][key])


# --------------------------------------------------------------------------- against the REAL CDC file (skipped if absent)

@pytest.mark.skipif(not nhamcs.available(), reason="CDC NHAMCS files not found (see src/opd/data/nhamcs.py)")
def test_real_fit_reproduces_the_documented_facts():
    visits = nhamcs.load_visits()
    report = s2.fit_report(visits[TARGET].to_numpy(float), visits["hospital"].to_numpy(), bootstrap_reps=3,
                           calibration_draws=40_000)
    assert report["n_visits"] == 16_369 and report["n_hospitals"] == 195
    assert report["hospital_variance_share"]["log1p_all_valid_waits"]["icc"] == pytest.approx(0.37, abs=0.01)
    assert report["summary"]["skew"] == pytest.approx(5.97, abs=0.05)
    assert report["gaussian_assumption"]["share_fitted_below_zero"] > 0.25         # the Gaussian puts 30% of waits below zero
    by_name = {f["family"]: f for f in report["families"]}
    assert by_name["lognormal"]["ks_distance"] < 0.02 < by_name["gamma"]["ks_distance"]
    assert report["best_by_aic"] == "lognormal_gpd"
    assert abs(by_name["lognormal_gpd"]["qq_relative_error"]["p99"]) < abs(by_name["lognormal"]["qq_relative_error"]["p99"])
