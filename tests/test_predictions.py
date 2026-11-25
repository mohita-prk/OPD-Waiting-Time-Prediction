import numpy as np
import pandas as pd
import pytest

from mp224.predictions import validate_holdout_predictions


def test_valid_holdout_output():
    holdout = pd.DataFrame({"record_id": ["R1", "R2"]})
    output = pd.DataFrame({"record_id": ["R1", "R2"], "prediction": [10.0, 20.0]})
    with pytest.raises(ValueError, match="250"):
        validate_holdout_predictions(holdout, output)


def test_output_requires_exact_columns():
    holdout = pd.DataFrame({"record_id": [f"R{i}" for i in range(250)]})
    output = pd.DataFrame(
        {
            "record_id": holdout["record_id"],
            "prediction": np.arange(250, dtype=float),
            "extra": np.zeros(250),
        }
    )
    with pytest.raises(ValueError, match="exactly record_id,prediction"):
        validate_holdout_predictions(holdout, output)


def test_output_rejects_missing_or_nonfinite_predictions():
    holdout = pd.DataFrame({"record_id": [f"R{i}" for i in range(250)]})
    output = pd.DataFrame(
        {
            "record_id": holdout["record_id"],
            "prediction": np.where(np.arange(250) == 10, np.nan, np.arange(250)),
        }
    )
    with pytest.raises(ValueError, match="missing"):
        validate_holdout_predictions(holdout, output)

    output["prediction"] = np.where(np.arange(250) == 10, np.inf, np.arange(250))
    with pytest.raises(ValueError, match="non-finite"):
        validate_holdout_predictions(holdout, output)


def test_output_matches_holdout_record_ids():
    holdout = pd.DataFrame({"record_id": [f"R{i}" for i in range(250)]})
    output = pd.DataFrame(
        {
            "record_id": [f"X{i}" for i in range(250)],
            "prediction": np.arange(250, dtype=float),
        }
    )
    with pytest.raises(ValueError, match="record_id"):
        validate_holdout_predictions(holdout, output)
