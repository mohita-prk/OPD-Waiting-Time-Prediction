import pandas as pd

from mp224.evaluation import calculate_mae, calculate_wing_mae


def test_mae_calculation():
    assert calculate_mae(pd.Series([10, 20]), [12, 18]) == 2.0


def test_wing_mae_has_three_required_wings():
    wings = pd.Series(["Old Wing", "New Wing", "Annexe"])
    target = pd.Series([10, 20, 30])
    predictions = [12, 16, 33]
    results = calculate_wing_mae(wings, target, predictions)
    assert set(results) == {"Old Wing", "New Wing", "Annexe"}
    assert results["Old Wing"] == 2.0
    assert results["New Wing"] == 4.0
    assert results["Annexe"] == 3.0
