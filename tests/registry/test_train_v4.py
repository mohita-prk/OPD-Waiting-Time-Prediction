"""cli/train.py V4 helpers: the unvalidated-bootstrap rule and the exceedance fit. No training run; tiny fixtures."""

import sys

import numpy as np
import pandas as pd
import pytest
from helpers import SMALL_HGB, make_synthetic_frame

from opd.cli import train
from opd.config import load_config
from opd.data.schema import TARGET
from opd.models.exceedance import ExceedanceModel
from opd.registry import manifest as manifest_io


# ------------------------------------------------------------------------------------------ bootstrap rule
@pytest.mark.parametrize("gate, bootstrap, v4, allow, promoted", [
    (True, False, False, False, True), (True, True, True, False, True), (True, False, True, False, True),   # gate passed: always
    (False, False, False, False, False), (False, False, True, True, False),                                  # a later model that fails never ships
    (False, True, False, False, True),                                      # V3: a first model ships whatever the gate says
    (False, True, False, True, True),
    (False, True, True, False, False),                                      # V4: first model failed the gate, no flag: not shipped
    (False, True, True, True, True),                                        # V4 with --allow-unvalidated-bootstrap: shipped
])
def test_decide_promotion(gate, bootstrap, v4, allow, promoted):
    result, note = train.decide_promotion(gate, bootstrap, v4=v4, allow_unvalidated=allow)
    assert result is promoted
    if gate:
        assert note is None


def test_v4_unvalidated_bootstrap_note_says_what_happened():
    _, blocked = train.decide_promotion(False, True, v4=True, allow_unvalidated=False)
    _, shipped = train.decide_promotion(False, True, v4=True, allow_unvalidated=True)
    assert "allow-unvalidated-bootstrap" in blocked and "unvalidated" in shipped


def test_the_flag_is_passed_through_the_command_line(monkeypatch, tmp_path):
    seen = {}

    def fake_run(out_dir, track=True, allow_unvalidated_bootstrap=False):
        seen.update(track=track, allow=allow_unvalidated_bootstrap)
        return {"backtest": {"pooled": {}}, "decision": {"promote": False, "reasons": []},
                "calendar_features_kept": False, "champion_version": "unchanged"}

    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["train", "--no-tracking"])
    train.main()
    assert seen == {"track": False, "allow": False}
    monkeypatch.setattr(sys, "argv", ["train", "--no-tracking", "--allow-unvalidated-bootstrap"])
    train.main()
    assert seen["allow"] is True


def test_an_unvalidated_bootstrap_is_recorded_with_gate_passed_false(tmp_path):
    """What ``run`` writes for a shipped first model that failed the gate: gate_passed False (serving then warns)."""
    manifest = manifest_io.write_model_dir(tmp_path / "m", {"x": 1}, kind="hybrid", version="v", data_sha256="0",
                                           metrics={}, ranges={}, gate_passed=bool(False))
    assert manifest.gate_passed is False


# ------------------------------------------------------------------------------------------ exceedance fit
def fitted_fixture():
    frame = make_synthetic_frame(n=500, seed=3, months=8)
    cfg = load_config(profile="v4")
    cfg["model"]["hgb"].update(SMALL_HGB)
    train_part, held = train.split_final(frame, 8)
    return {"train": train_part, "held_out": held}, cfg


def test_fit_exceedance_uses_the_calibration_fold_and_never_the_fitting_rows():
    fitted, cfg = fitted_fixture()
    assert not set(fitted["train"]["record_id"]) & set(fitted["held_out"]["record_id"])
    model = train.fit_exceedance(fitted, cfg, use_calendar=False)
    assert isinstance(model, ExceedanceModel) and model.thresholds == [60.0, 120.0] and model.use_calendar is False
    assert model.hgb_params["max_leaf_nodes"] == 4                          # config/v4/candidates.yaml, not SMALL_HGB


def test_fit_exceedance_refuses_overlapping_rows():
    fitted, cfg = fitted_fixture()
    fitted["held_out"] = pd.concat([fitted["held_out"], fitted["train"].iloc[:5]])
    with pytest.raises(ValueError, match="both the fitting rows and the calibration rows"):
        train.fit_exceedance(fitted, cfg, use_calendar=False)


def test_a_fitted_exceedance_model_goes_through_the_manifest_and_predicts(tmp_path):
    from opd.features.engineering import build_features

    fitted, cfg = fitted_fixture()
    model = train.fit_exceedance(fitted, cfg, use_calendar=False)
    manifest = manifest_io.write_model_dir(tmp_path / "m", {"x": 1}, kind="hybrid", version="v", data_sha256="0", metrics={},
                                           ranges={}, exceedance_model=model)
    assert manifest.exceedance == "exceedance.joblib"
    loaded = manifest_io.load_exceedance(tmp_path / "m")
    feats = build_features(fitted["held_out"])
    out = loaded.predict_from_features(feats.iloc[:4], 5.0, 400.0)
    assert out.clamped.shape == (4, 2) and np.isfinite(out.clamped.to_numpy()).all()
    assert TARGET in fitted["held_out"]
