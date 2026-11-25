from pathlib import Path

import pytest

from app.api.model_loader import load_hgb_challenger


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_hgb_artifact_loading_separate_from_champion():
    artifact = PROJECT_ROOT / "models" / "hgb_challenger.joblib"
    if not artifact.is_file():
        pytest.skip("HGB challenger artifact is created only after controlled evaluation")
    challenger = load_hgb_challenger(PROJECT_ROOT)
    assert challenger.version == 0
    assert challenger.uri.startswith("joblib://")
    assert hasattr(champion_pipeline := challenger.pipeline, "predict")
