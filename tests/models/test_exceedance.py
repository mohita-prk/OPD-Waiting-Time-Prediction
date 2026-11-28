"""P(wait > t) model (V4, S3): clamping, calibration rows, pickling, manifest field. Tiny hand-made data only."""

import json
import pickle

import joblib
import numpy as np
import pandas as pd
import pytest
from helpers import SMALL_HGB, linear_frame

from opd.features.engineering import build_features
from opd.interfaces import Manifest
from opd.models.exceedance import (
    CLAMP_DOWN,
    CLAMP_UP,
    ExceedanceModel,
    clamp_exceedance,
    exceedance_settings,
    threshold_key,
)
from opd.registry import manifest as manifest_io

T = [60.0, 120.0]


# ------------------------------------------------------------------------------------------------------ clamping
def test_clamp_forces_high_probability_at_or_below_low_and_low_probability_at_or_above_high():
    raw = np.array([[0.30, 0.05], [0.30, 0.05], [0.30, 0.50]])
    low = np.array([60.0, 10.0, 10.0])
    high = np.array([500.0, 500.0, 120.0])
    out = clamp_exceedance(raw, T, low, high)
    assert out[0, 0] == CLAMP_UP == 0.9              # row 0: 60 <= low 60 -> p = max(p, 0.9)
    assert out[1, 0] == 0.30                         # row 1: 60 > low 10: untouched
    assert out[2, 1] == CLAMP_DOWN == 0.1            # row 2: 120 >= high 120 -> p = min(p, 0.1)


def test_clamp_boundaries_are_inclusive_and_exact():
    raw = np.array([[0.30, 0.05]])
    # t = 60 is exactly low -> raised to 0.9; the 120 value is raised as well by the monotone step (60 >= 120)
    out = clamp_exceedance(raw, T, 60.0, 500.0)
    assert out[0, 0] == 0.9 and out[0, 1] == 0.05
    out = clamp_exceedance(raw, T, 59.999, 500.0)    # just below the threshold: no raise
    assert out[0, 0] == 0.30 and out[0, 1] == 0.05
    raw_hi = np.array([[0.50, 0.40]])
    out = clamp_exceedance(raw_hi, T, 1.0, 120.0)    # t = 120 = high -> lowered to 0.1
    assert out[0, 1] == CLAMP_DOWN == 0.1 and out[0, 0] == 0.50
    out = clamp_exceedance(raw_hi, T, 1.0, 120.001)  # just above: no lowering
    assert out[0, 1] == 0.40


def test_clamp_enforces_non_increasing_probability_in_the_threshold():
    raw = np.array([[0.10, 0.40]])                   # p60 < p120 is impossible
    out = clamp_exceedance(raw, T, 1.0, 1000.0)
    assert out[0, 0] >= out[0, 1] and out[0, 1] == 0.40 and out[0, 0] == 0.40   # lower threshold raised, never the higher lowered
    wide = clamp_exceedance(np.random.default_rng(0).uniform(size=(200, 3)), [60, 120, 200], 20.0, 900.0)
    assert (np.diff(wide, axis=1) <= 1e-12).all()


def test_clamp_keeps_both_range_rules_after_the_monotone_step():
    rng = np.random.default_rng(1)
    thresholds = [30.0, 60.0, 120.0, 200.0]
    raw = rng.uniform(size=(500, 4))
    low = rng.uniform(1, 150, 500)
    high = low + rng.uniform(0, 250, 500)
    out = clamp_exceedance(raw, thresholds, low, high)
    t = np.array(thresholds)[None, :]
    assert (out[(t <= low[:, None]) & np.ones_like(out, bool)] >= CLAMP_UP - 1e-12).all()
    mask_high = (t >= high[:, None]) & ~(t <= low[:, None])
    assert (out[mask_high] <= CLAMP_DOWN + 1e-12).all()
    assert (np.diff(out, axis=1) <= 1e-12).all()


def test_clamp_works_with_unsorted_thresholds_and_a_single_row_vector():
    out = clamp_exceedance([0.1, 0.5], [120.0, 60.0], 1.0, 1000.0)    # columns are (120, 60): p60=0.5 >= p120=0.1 already
    assert out.shape == (1, 2) and out[0, 0] == 0.1 and out[0, 1] == 0.5


def test_threshold_keys():
    assert threshold_key(60) == "gt_60" and threshold_key(120.0) == "gt_120" and threshold_key(7.5) == "gt_7.5"


# ------------------------------------------------------------------------------------------------------ fitting
def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    wait = np.exp(3.5 + 0.8 * x[:, 0] + rng.normal(0, 0.5, n))
    return x, wait


def test_probabilities_are_in_range_and_follow_the_signal():
    x, wait = toy()
    model = ExceedanceModel(T, SMALL_HGB, seed=1).fit(x[:400], wait[:400], x[400:], wait[400:])
    p = model.predict_proba(x[400:], 1.0, 10_000.0)
    assert list(p.columns) == ["gt_60", "gt_120"] and ((p >= 0) & (p <= 1)).all().all()
    assert (p["gt_60"] >= p["gt_120"] - 1e-12).all()
    assert np.corrcoef(p["gt_60"], x[400:, 0])[0, 1] > 0.3          # more wait with larger x0
    raw = model.predict_raw(x[400:])
    assert raw.shape == p.shape


def test_predict_returns_raw_and_clamped_so_brier_before_and_after_can_be_reported():
    x, wait = toy()
    model = ExceedanceModel(T, SMALL_HGB, seed=1).fit(x[:400], wait[:400], x[400:], wait[400:])
    result = model.predict(x[400:], low=np.full(200, 70.0), high=np.full(200, 100.0))     # t=60 <= 70 -> raised; 120 >= 100 -> lowered
    assert (result.clamped["gt_60"] >= 0.9 - 1e-12).all() and (result.clamped["gt_120"] <= 0.1 + 1e-12).all()
    assert not np.allclose(result.raw.to_numpy(), result.clamped.to_numpy())
    z = (wait[400:] > 60).astype(float)
    assert ((result.raw["gt_60"] - z) ** 2).mean() != ((result.clamped["gt_60"] - z) ** 2).mean()


def test_calibration_rows_that_are_also_fitting_rows_are_refused():
    x, wait = toy(200)
    model = ExceedanceModel(T, SMALL_HGB)
    with pytest.raises(ValueError, match="both the fitting rows and the calibration rows"):
        model.fit(x[:100], wait[:100], x[50:150], wait[50:150], fit_ids=np.arange(100), cal_ids=np.arange(50, 150))
    model.fit(x[:100], wait[:100], x[100:], wait[100:], fit_ids=np.arange(100), cal_ids=np.arange(100, 200))   # disjoint: fine


def test_isotonic_map_is_fitted_on_the_calibration_rows_only():
    """Changing the calibration rows changes the output; with a frozen classifier the fitting rows are not refit."""
    x, wait = toy()
    a = ExceedanceModel(T, SMALL_HGB, seed=3).fit(x[:400], wait[:400], x[400:500], wait[400:500])
    b = ExceedanceModel(T, SMALL_HGB, seed=3).fit(x[:400], wait[:400], x[500:], wait[500:])
    test = x[:50]
    assert not np.allclose(a.predict_raw(test).to_numpy(), b.predict_raw(test).to_numpy())
    clf_a = a.heads_[0].model.estimator.estimator
    clf_b = b.heads_[0].model.estimator.estimator
    assert np.allclose(clf_a.predict_proba(test), clf_b.predict_proba(test))          # the classifiers are identical


def test_a_threshold_with_one_class_in_the_fitting_rows_gives_a_constant_and_one_in_calibration_stays_uncalibrated():
    x, wait = toy(300)
    model = ExceedanceModel([1.0, 60.0, 1e6], SMALL_HGB).fit(x[:200], wait[:200], x[200:], wait[200:])
    assert model.head_kinds() == {"gt_1": "constant", "gt_60": "calibrated", "gt_1000000": "constant"}
    p = model.predict_raw(x[:5])
    assert (p["gt_1"] == 1.0).all() and (p["gt_1000000"] == 0.0).all()
    single = ExceedanceModel([60.0], SMALL_HGB).fit(x[:200], wait[:200], x[200:210], np.full(10, 1e5))
    assert single.head_kinds() == {"gt_60": "uncalibrated"} and single.predict_raw(x[:3]).notna().all().all()


def test_unsorted_thresholds_are_rejected():
    with pytest.raises(ValueError, match="strictly increasing"):
        ExceedanceModel([120.0, 60.0], SMALL_HGB)


def test_model_is_picklable_and_joblib_round_trips_to_the_same_numbers(tmp_path):
    x, wait = toy()
    model = ExceedanceModel(T, SMALL_HGB, seed=2).fit(x[:400], wait[:400], x[400:], wait[400:])
    clone = pickle.loads(pickle.dumps(model))
    joblib.dump(model, tmp_path / "e.joblib")
    loaded = joblib.load(tmp_path / "e.joblib")
    for other in (clone, loaded):
        assert np.allclose(other.predict_raw(x[:30]).to_numpy(), model.predict_raw(x[:30]).to_numpy())


def test_feature_frame_interface_uses_the_hybrids_matrix():
    frame = linear_frame()
    feats = build_features(frame)
    model = ExceedanceModel(T, SMALL_HGB, use_calendar=False)
    with pytest.raises(ValueError):
        ExceedanceModel(T, SMALL_HGB).matrix(feats)                                      # plain-matrix model has no frame interface
    model.fit_from_features(feats[:400], frame["wait_min"][:400], feats[400:], frame["wait_min"][400:],
                            fit_ids=frame["record_id"][:400], cal_ids=frame["record_id"][400:])
    result = model.predict_from_features(feats.iloc[:3], 10.0, 500.0)
    assert result.clamped.shape == (3, 2)


def test_settings_come_from_the_v4_config_files():
    settings = exceedance_settings()
    assert settings["thresholds"] == [60.0, 120.0] and settings["calibration"] == "isotonic"
    assert settings["hgb"] == {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 4, "min_samples_leaf": 20,
                               "l2_regularization": 1.0}


# ------------------------------------------------------------------------------------------------------ manifest
OLD_MANIFEST = {"version": "v", "kind": "hybrid", "created_at": "2026-01-01T00:00:00Z", "artifact": "model.joblib",
                "artifact_sha256": "a", "data_sha256": "b", "metrics": {}, "feature_ranges": {}, "calibration": None,
                "fallback": None, "fallback_sha256": None, "config": {}, "environment": {}, "gate_passed": True,
                "calibration_sha256": None, "fallback_calibration": None}


def test_older_manifests_without_the_exceedance_fields_still_load():
    manifest = Manifest.from_json(json.dumps(OLD_MANIFEST))
    assert manifest.exceedance is None and manifest.exceedance_sha256 is None


def test_manifest_round_trips_the_exceedance_fields_and_the_loader_checks_the_hash(tmp_path):
    x, wait = toy()
    model = ExceedanceModel(T, SMALL_HGB).fit(x[:400], wait[:400], x[400:], wait[400:])
    from helpers import build_model_dir

    build_model_dir(tmp_path / "plain")
    assert manifest_io.load_exceedance(tmp_path / "plain") is None                       # no exceedance listed: None, no error
    manifest = manifest_io.write_model_dir(
        tmp_path / "m", model, kind="exceedance", version="t", data_sha256="0", metrics={}, ranges={}, exceedance_model=model)
    assert manifest.exceedance == "exceedance.joblib" and manifest.exceedance_sha256
    loaded = manifest_io.load_exceedance(tmp_path / "m")
    assert np.allclose(loaded.predict_raw(x[:10]).to_numpy(), model.predict_raw(x[:10]).to_numpy())
    (tmp_path / "m" / "exceedance.joblib").write_bytes(b"tampered")
    with pytest.raises(manifest_io.ModelIntegrityError):
        manifest_io.load_exceedance(tmp_path / "m")


def test_write_model_dir_without_an_exceedance_model_writes_none(tmp_path):
    from helpers import build_model_dir

    manifest = build_model_dir(tmp_path / "d")
    assert manifest.exceedance is None and not (tmp_path / "d" / "exceedance.joblib").exists()
    assert pd.Series(json.loads((tmp_path / "d" / "manifest.json").read_text())).get("exceedance") is None
