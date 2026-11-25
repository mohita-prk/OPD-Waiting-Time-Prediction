import numpy as np
import pandas as pd

from mp224.monitoring import calculate_psi


def test_psi_is_zero_for_identical_distributions():
    reference = pd.Series([1, 2, 3, 4, 5])
    result = calculate_psi(reference, reference, bin_count=10, epsilon=1e-6)
    assert abs(result["psi"]) < 1e-12
    assert len(result["bin_boundaries"]) == 11
    assert len(result["reference_proportion"]) == 10
    assert len(result["current_proportion"]) == 10


def test_psi_handles_empty_bins_safely():
    reference = pd.Series([0.0] * 100)
    current = pd.Series([1.0] * 100)
    result = calculate_psi(reference, current, bin_count=10, epsilon=1e-6)
    assert np.isfinite(result["psi"])


def test_psi_rejects_empty_numeric_feature():
    import pytest

    with pytest.raises(ValueError):
        calculate_psi(pd.Series([None, None]), pd.Series([1, 2]))
