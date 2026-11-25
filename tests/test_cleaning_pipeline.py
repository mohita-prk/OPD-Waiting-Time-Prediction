import pandas as pd

from mp224.cleaning import clean_train


def test_duplicate_removal_and_target_and_distance_cleaning():
    config = {
        "cleaning": {
            "sentinel_column": "avg_consult_min",
            "sentinel_value": -999,
            "stuck_sensor_column": "lab_tests_pending",
            "stuck_sensor_value": 27,
            "stuck_sensor_start_index": 0,
            "stuck_sensor_end_index": 2,
            "target_column": "wait_min",
            "target_typo_threshold": 200,
            "target_correction_divisor": 10,
            "distance_metre_threshold_km": 100,
            "distance_metre_divisor": 1000,
        }
    }
    frame = pd.DataFrame(
        [
            ["A", 7800.0, -999, 27, 540],
            ["B", 20.0, 12.0, 27, 73],
            ["B", 20.0, 12.0, 27, 73],
        ],
        columns=[
            "record_id",
            "distance_km",
            "avg_consult_min",
            "lab_tests_pending",
            "wait_min",
        ],
    )
    cleaned, stats = clean_train(frame, config)
    assert len(cleaned) == 2
    assert stats.duplicate_rows_removed == 1
    assert stats.distance_values_converted == 1
    assert stats.target_values_corrected == 1
    assert stats.sentinel_values_replaced == 1
    assert stats.stuck_sensor_values_marked_missing == 3
    assert cleaned["distance_km"].tolist() == [7.8, 20.0]
