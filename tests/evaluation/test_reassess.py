"""Post-hoc reassessment of the original v2 predictions (Mohita)."""

import numpy as np
import pandas as pd
import pytest

from opd.cli import reassess_v2
from opd.config import load_config


@pytest.fixture(scope="module")
def cfg():
    config = load_config()
    config["evaluation"]["bootstrap"] = {"block_days": 3, "reps": 300, "seed": 3}
    return config


def predictions(v2_error: float, hgb_error: float, months=(4, 5, 6)) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    parts = []
    for month in months:
        dates = pd.to_datetime(np.repeat(pd.date_range(f"2026-{month:02d}-01", periods=20).to_numpy(), 4)).strftime("%Y-%m-%d")
        actual = rng.normal(80, 15, len(dates))
        ids = [f"R{month}{i}" for i in range(len(dates))]
        for name, error in (("hybrid_conformal_online", v2_error), ("hgb", hgb_error), ("rf", hgb_error + 1)):
            point = actual + error
            parts.append(pd.DataFrame({"candidate": name, "window": f"2026-{month:02d}", "record_id": ids, "date": dates,
                                       "actual": actual, "p10": point - 10, "p50": point, "p90": point + 10,
                                       "estimate": point if name == "hybrid_conformal_online" else np.nan}))
    legacy = parts[0].assign(window="legacy_last30")
    return pd.concat([*parts, legacy], ignore_index=True)


def test_reassessment_labels_itself_excludes_the_legacy_window_and_gives_verdicts(cfg):
    result = reassess_v2.reassess(predictions(v2_error=1.0, hgb_error=6.0), cfg)
    assert "POST HOC" in result["label"] and result["months"] == ["2026-04", "2026-05", "2026-06"]
    assert result["pooled_all_months"]["vs_hgb"]["n_rows"] == 240          # 3 months x 80 rows, legacy rows not counted
    assert result["pooled_all_months"]["vs_hgb"]["verdict"] == "BETTER"
    assert result["pooled_all_months"]["vs_rf"]["verdict"] == "BETTER"
    assert set(result["by_month"]["2026-05"]) == {"windows", "vs_hgb", "vs_rf", "coverage"}
    assert "POST HOC" in reassess_v2.markdown(result)


def test_a_worse_v2_is_reported_as_worse(cfg):
    result = reassess_v2.reassess(predictions(v2_error=6.0, hgb_error=1.0), cfg)
    assert result["pooled_all_months"]["vs_hgb"]["verdict"] == "WORSE"
    assert result["pooled_without_last_month"]["windows"] == ["2026-04", "2026-05"]
