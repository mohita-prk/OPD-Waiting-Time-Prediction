"""Benchmark comparators: the physics formula alone and the old project's models.

They exist so every new model is judged against what the project had before, on the same
windows. All of them use only the original 8 raw features (no engineered features).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from opd.data.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_FEATURES, TARGET
from opd.features.baseline import physics_baseline


def _as_point(values) -> pd.DataFrame:
    p50 = pd.Series(values).clip(lower=0.5).to_numpy()
    return pd.DataFrame({"p10": p50, "p50": p50, "p90": p50})


def _legacy_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", numeric, list(NUMERIC_FEATURES)),
                              ("categorical", categorical, list(CATEGORICAL_FEATURES))])


class PhysicsBaselineCandidate:
    """The queue formula on its own: needs no training."""

    has_interval = False

    def __init__(self, kind: str = "simple", default_consult_min: float = 12.5):
        self.kind = kind
        self.default_consult_min = default_consult_min
        self.name = f"baseline_{kind}"

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame | None) -> None:
        return None

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = _as_point(physics_baseline(frame, self.kind, self.default_consult_min).to_numpy())
        out.index = frame.index
        return out


class _PointRegressorCandidate:
    """Shared plumbing for a scikit-learn pipeline on the raw features."""

    has_interval = False
    name = "point"

    def _build(self) -> Pipeline:  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame | None) -> None:
        data = pd.concat([train, calibration]) if calibration is not None else train
        self.pipeline_ = self._build()
        self.pipeline_.fit(data[list(RAW_FEATURES)], data[TARGET].astype(float))

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = _as_point(self.pipeline_.predict(frame[list(RAW_FEATURES)]))
        out.index = frame.index
        return out


class LegacyRandomForestCandidate(_PointRegressorCandidate):
    """The v1/v2 model of the old project (Random Forest)."""

    name = "rf"

    def __init__(self, cfg: dict):
        self.params = cfg["legacy"]["random_forest"]
        self.seed = cfg["legacy"]["random_state"]

    def _build(self) -> Pipeline:
        model = RandomForestRegressor(random_state=self.seed, **self.params)
        return Pipeline([("preprocessor", _legacy_preprocessor()), ("model", model)])


class PlainHGBCandidate(_PointRegressorCandidate):
    """The old project's HistGradientBoosting challenger (raw features, no physics baseline)."""

    name = "hgb"

    def __init__(self, cfg: dict):
        self.params = cfg["legacy"]["hgb"]
        self.seed = cfg["legacy"]["random_state"]

    def _build(self) -> Pipeline:
        model = HistGradientBoostingRegressor(random_state=self.seed, **self.params)
        return Pipeline([("preprocessor", _legacy_preprocessor()), ("model", model)])


class RidgeScaledCandidate(_PointRegressorCandidate):
    """Regularised linear model on standardised features: the case where scaling is needed.

    The imputer and ``StandardScaler`` sit inside the pipeline, so they are fitted on the training data of
    each window only (never on the months being predicted). Trees and plain least squares do not need scaling.
    """

    name = "ridge_scaled"

    def _build(self) -> Pipeline:
        return Pipeline([("preprocessor", _legacy_preprocessor()),
                         ("model", RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)))])


class PrevMonthWingMean:
    """Naive baseline: predict the mean wait of the most recent labelled month, for the same wing.

    The calibration month is that month. A wing not seen there gets the overall mean of the month.
    A model has to beat this to show it learned anything beyond "last month, per wing".
    """

    has_interval = False
    name = "prev_month_wing_mean"

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame | None) -> None:
        recent = calibration if calibration is not None and len(calibration) else train
        self.by_wing_ = recent.groupby("wing")[TARGET].mean().to_dict()
        self.overall_ = float(recent[TARGET].mean())

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = _as_point(frame["wing"].map(self.by_wing_).fillna(self.overall_).to_numpy())
        out.index = frame.index
        return out


class TrainMedian(_PointRegressorCandidate):
    """Naive baseline: the median wait of everything seen so far, whatever the inputs."""

    name = "train_median"

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame | None) -> None:
        data = pd.concat([train, calibration]) if calibration is not None else train
        self.model_ = DummyRegressor(strategy="median").fit(data[list(RAW_FEATURES)], data[TARGET].astype(float))

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = _as_point(self.model_.predict(frame[list(RAW_FEATURES)]))
        out.index = frame.index
        return out


def legacy_factories(cfg: dict) -> dict:
    """Factories for the comparators, keyed by candidate name."""
    kind = cfg["baseline"]["kind"]
    default = cfg["features"]["default_avg_consult_min"]
    return {
        f"baseline_{kind}": lambda: PhysicsBaselineCandidate(kind, default),
        "rf": lambda: LegacyRandomForestCandidate(cfg),
        "hgb": lambda: PlainHGBCandidate(cfg),
        "ridge_scaled": lambda: RidgeScaledCandidate(),
        "prev_month_wing_mean": lambda: PrevMonthWingMean(),
        "train_median": lambda: TrainMedian(),
    }
