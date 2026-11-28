"""Backtest candidates for the v2 models, and hyperparameter tuning."""

from __future__ import annotations

import copy
import itertools

import pandas as pd

from opd.data.schema import TARGET
from opd.evaluation.backtest import run_backtest
from opd.features.engineering import build_features
from opd.models.glm_fallback import GammaGLMFallback
from opd.models.hybrid import HybridModel
from opd.models.plain_gbm import PlainQuantileGBM


class _ModelCandidate:
    """Fits a model on every row it is given (training + calibration months)."""

    has_interval = True
    name = "model"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.baseline_kind = cfg["baseline"]["kind"]
        self.default_consult = cfg["features"]["default_avg_consult_min"]

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        return build_features(frame, baseline_kind=self.baseline_kind,
                              default_consult_min=self.default_consult)

    def _new_model(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame | None) -> None:
        data = pd.concat([train, calibration]) if calibration is not None else train
        self.model_ = self._new_model().fit(self._features(data), data[TARGET].astype(float))

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.model_.predict_quantiles(self._features(frame))


class HybridCandidate(_ModelCandidate):
    def __init__(self, cfg: dict, *, use_calendar: bool | None = None, name: str = "hybrid"):
        super().__init__(cfg)
        self.name = name
        self.use_calendar = cfg["features"]["use_calendar"] if use_calendar is None else use_calendar

    def _new_model(self) -> HybridModel:
        return HybridModel(self.cfg["model"]["hgb"], use_calendar=self.use_calendar,
                           seed=self.cfg["model"]["random_state"])


class PlainGBMCandidate(_ModelCandidate):
    name = "plain_gbm"

    def _new_model(self) -> PlainQuantileGBM:
        return PlainQuantileGBM(self.cfg["model"]["hgb"],
                                use_calendar=self.cfg["features"]["use_calendar"],
                                seed=self.cfg["model"]["random_state"])


class GLMCandidate(_ModelCandidate):
    name = "glm"

    def _new_model(self) -> GammaGLMFallback:
        glm = self.cfg["model"]["glm"]
        return GammaGLMFallback(alpha=glm["alpha"], max_iter=glm["max_iter"])


def tune_hybrid(frame: pd.DataFrame, cfg: dict) -> tuple[dict, pd.DataFrame]:
    """Grid search over the settings in ``model.grid``.

    Only test windows up to ``evaluation.tune_until_month`` (June) are used, so the July/August
    windows stay untouched for reporting. The criterion is pooled pinball loss.
    """
    grid = cfg["model"]["grid"]
    keys = sorted(grid)
    rows = []
    for values in itertools.product(*(grid[k] for k in keys)):
        trial = copy.deepcopy(cfg)
        trial["model"]["hgb"].update(dict(zip(keys, values, strict=True)))
        report = run_backtest({"trial": lambda trial=trial: HybridCandidate(trial)}, frame, cfg,
                              last_month=cfg["evaluation"]["tune_until_month"],
                              include_legacy=False)
        pooled = report.pooled["trial"]
        rows.append({**dict(zip(keys, values, strict=True)), "pinball": pooled["pinball"],
                     "mae": pooled["mae"], "coverage": pooled["coverage"]})
    table = pd.DataFrame(rows).sort_values("pinball").reset_index(drop=True)
    best = {k: table.loc[0, k] for k in keys}
    best = {k: (int(v) if float(v).is_integer() and k != "learning_rate" else float(v))
            for k, v in best.items()}
    return best, table
