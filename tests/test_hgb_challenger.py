from pathlib import Path

import pandas as pd

from mp224.hgb_challenger import (
    build_hgb_pipeline,
    split_later_chronologically,
    train_and_evaluate_hgb,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_hgb_hyperparameters():
    import yaml

    params = yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text(encoding="utf-8"))
    pipeline = build_hgb_pipeline(params)
    model = pipeline.named_steps["model"]
    assert model.max_iter == 300
    assert model.learning_rate == 0.05
    assert model.max_leaf_nodes == 31
    assert model.l2_regularization == 1.0
    assert model.random_state == 42


def test_chronological_split():
    later = pd.DataFrame(
        {
            "date": ["2026-08-02", "2026-07-01", "2026-07-03", "2026-07-02"],
            "record_id": ["R4", "R1", "R3", "R2"],
        }
    )
    first, final = split_later_chronologically(later, 0.70)
    assert first["record_id"].tolist() == ["R1", "R2"]
    assert final["record_id"].tolist() == ["R3", "R4"]


def test_hgb_actual_evaluation():
    result = train_and_evaluate_hgb(PROJECT_ROOT)
    assert result.first_70_rows == 210
    assert result.last_30_rows == 90
    assert result.overall_mae >= 0
    assert result.rmse >= 0
    assert -1 <= result.r2 <= 1
    assert set(result.wing_mae) == {"Old Wing", "New Wing", "Annexe"}
    assert set(result.department_mae) == {"General", "Orthopaedics", "Paediatrics"}
    assert result.high_wait_mae >= 0
