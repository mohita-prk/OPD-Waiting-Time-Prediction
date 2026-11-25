import pandas as pd
import pytest

from mp224.retraining import calculate_percentage_improvement, split_later_chronologically


def test_later_split_is_exactly_70_30_and_chronological():
    later = pd.DataFrame(
        {
            "date": ["2026-08-02", "2026-07-01", "2026-07-03", "2026-07-02"] ,
            "record_id": ["R4", "R1", "R3", "R2"],
            "wait_min": [4, 1, 3, 2],
        }
    )
    training, comparison = split_later_chronologically(later, 0.70)
    assert training["record_id"].tolist() == ["R1", "R2"]
    assert comparison["record_id"].tolist() == ["R3", "R4"]


def test_split_rejects_empty_partitions():
    later = pd.DataFrame({"date": ["2026-07-01"], "record_id": ["R1"]})
    with pytest.raises(ValueError):
        split_later_chronologically(later, 0.70)


def test_percentage_improvement():
    assert calculate_percentage_improvement(20.0, 18.0) == pytest.approx(0.10)


def test_percentage_improvement_rejects_zero_v1_mae():
    with pytest.raises(ValueError):
        calculate_percentage_improvement(0.0, 1.0)
