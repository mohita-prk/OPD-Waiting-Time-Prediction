"""Shared fixtures."""

import pandas as pd
import pytest
from helpers import make_synthetic_frame


@pytest.fixture()
def synthetic_frame() -> pd.DataFrame:
    return make_synthetic_frame()


@pytest.fixture()
def small_frame() -> pd.DataFrame:
    return make_synthetic_frame(n=120, seed=1, months=4)


@pytest.fixture(scope="session")
def deployed_model(tmp_path_factory):
    """A small champion + challenger, built once per test session."""
    from helpers import build_model_dir

    root = tmp_path_factory.mktemp("deployed")
    build_model_dir(root / "champion", "hybrid")
    build_model_dir(root / "challenger", "plain_gbm", seed=1)
    return root
