"""The full v2 pipeline as backtest candidates: hybrid model + conformal range (+ online bias).

Unlike the model-only candidates, these train on the training months only and keep the
calibration month for the conformal scores, exactly as the deployed system does.

Two options address the July failure (v2 never trained on the newest month, and split conformal assumes the
future looks like the calibration month):

* ``refit``: after the scores are measured, refit the model on train + calibration so it has seen the newest month.
* ``aci_gamma``: adaptive conformal inference (Gibbs and Candes 2021, eq. 2) in the online replay.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from opd.calibration.combine import combine
from opd.calibration.conformal import ConformalCQR, aci_update, conformity_scores
from opd.calibration.online_bias import OnlineBias
from opd.data.schema import TARGET
from opd.features.engineering import build_features
from opd.models.hybrid import HybridModel


@dataclass(frozen=True)
class Transform:
    """A strictly increasing map applied to minutes before calibration (``forward``) and its inverse.

    The conformal margin, the online bias and the ACI level then live on the transformed scale, so the
    range is additive there and (for ``LOG1P``) multiplicative in minutes. ``IDENTITY`` (the default)
    leaves the V3 code path untouched.
    """

    name: str
    forward: Callable
    inverse: Callable

    @property
    def is_identity(self) -> bool:
        return self.name == "identity"


IDENTITY = Transform("identity", lambda x: x, lambda x: x)
LOG1P = Transform("log1p", np.log1p, np.expm1)


class ConformalCandidate:
    has_interval = True

    """Hybrid model plus a conformal range.

    ``refit=True`` is a **heuristic**: the conformity scores are measured on a model trained on ``train`` only
    (so they are honest out-of-sample errors), and then the model is refit on ``train + calibration`` so it has
    seen the newest month. The final predictor differs from the one that produced the scores, so the formal
    finite-sample coverage guarantee no longer holds. Coverage is checked empirically, never assumed.

    ``transform`` (default ``IDENTITY``, i.e. V3 behaviour): with ``LOG1P`` the model's minutes are mapped to
    g(y) = log(y + 1), the conformal scores, the ``q_hat`` margin and the online bias are computed there, and
    the range is mapped back to minutes before ``combine`` (so the headline blend stays in minutes).
    ``model_factory`` builds the model instead of ``HybridModel`` (it must expose ``fit(features, y)`` and
    ``predict_quantiles(features)`` in minutes), e.g. a ``LogHybrid`` from ``opd.models.log_hybrid``.
    """

    def __init__(self, cfg: dict, *, name: str = "hybrid_conformal", use_calendar: bool | None = None,
                 refit: bool = False, transform: Transform | None = None, model_factory: Callable | None = None):
        self.cfg = cfg
        self.transform = IDENTITY if transform is None else transform
        self.model_factory = model_factory
        self.name = name
        self.serving = cfg["serving"]
        self.use_calendar = cfg["features"]["use_calendar"] if use_calendar is None else use_calendar
        self.refit = refit

    def _new_model(self):
        if self.model_factory is not None:
            return self.model_factory()
        return HybridModel(self.cfg["model"]["hgb"], use_calendar=self.use_calendar,
                           seed=self.cfg["model"]["random_state"])

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        return build_features(frame, baseline_kind=self.cfg["baseline"]["kind"],
                              default_consult_min=self.cfg["features"]["default_avg_consult_min"])

    def _raw(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.model_.predict_quantiles(self._features(frame))

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame | None) -> None:
        self.model_ = self._new_model()
        self.model_.fit(self._features(train), train[TARGET].astype(float))
        self.conformal_ = ConformalCQR(self.serving["alpha"], self.serving["conformal_window"])
        if calibration is not None and len(calibration):
            raw = self._raw(calibration)
            if self.transform.is_identity:
                self.conformal_.fit(raw["p10"], raw["p90"], calibration[TARGET])
            else:
                fwd = self.transform.forward
                self.conformal_.fit(fwd(raw["p10"].to_numpy(float)), fwd(raw["p90"].to_numpy(float)),
                                    fwd(calibration[TARGET].to_numpy(float)))
            if self.refit:
                everything = pd.concat([train, calibration])
                self.model_ = self._new_model()
                self.model_.fit(self._features(everything), everything[TARGET].astype(float))

    def _shifted_range(self, z10, z50, z90, *, bias=0.0, q_hat=0.0):
        """Bias and conformal margin applied on the transformed scale, returned in minutes."""
        inv = self.transform.inverse
        return inv(z10 + bias - q_hat), inv(z50 + bias), inv(z90 + bias + q_hat)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        raw = self._raw(frame)
        if self.transform.is_identity:
            low, mid, high, estimate = combine(raw["p10"], raw["p50"], raw["p90"],
                                               q_hat=self.conformal_.q_hat,
                                               blend=self.serving["headline_blend"])
        else:
            fwd = self.transform.forward
            lo, md, hi = self._shifted_range(*(fwd(raw[c].to_numpy(float)) for c in ("p10", "p50", "p90")),
                                             q_hat=self.conformal_.q_hat)
            low, mid, high, estimate = combine(lo, md, hi, blend=self.serving["headline_blend"])
        return pd.DataFrame({"p10": low, "p50": mid, "p90": high, "estimate": estimate},
                            index=frame.index)


class OnlineCandidate(ConformalCandidate):
    """Adds the per-wing online bias: replays the month in order and learns from outcomes.

    Outcomes arrive ``feedback_delay`` rows after the prediction (a patient's real wait is only
    known once they have been seen), and the state starts cold at the beginning of each window.
    """

    def __init__(self, cfg: dict, *, name: str = "hybrid_conformal_online", feedback_delay: int = 5,
                 use_calendar: bool | None = None, refit: bool = False, aci_gamma: float = 0.0,
                 transform: Transform | None = None, model_factory: Callable | None = None,
                 bias_cap: float | None = None):
        super().__init__(cfg, name=name, use_calendar=use_calendar, refit=refit, transform=transform,
                         model_factory=model_factory)
        self.feedback_delay = feedback_delay
        self.aci_gamma = aci_gamma
        # the online bias lives on the transformed scale, so its cap is in transformed units; the config value
        # (minutes) applies only to the identity transform
        self.bias_cap = bias_cap

    def predict_with_feedback(self, frame: pd.DataFrame, actuals: pd.Series) -> pd.DataFrame:
        raw = self._raw(frame)
        conformal = copy.deepcopy(self.conformal_)
        identity = self.transform.is_identity
        if not identity and self.bias_cap is None:
            raise ValueError("a non-identity transform needs bias_cap in transformed units (not minutes)")
        cap = self.serving["bias_cap_minutes"] if self.bias_cap is None else self.bias_cap
        bias = OnlineBias(self.serving["bias_lambda"], cap)
        wings = frame["wing"].to_numpy()
        y = actuals.to_numpy(dtype=float)
        p10, p50, p90 = (raw[c].to_numpy() for c in ("p10", "p50", "p90"))
        y_minutes = y
        if not identity:                      # everything the loop learns from is on the transformed scale
            p10, p50, p90, y = (self.transform.forward(a) for a in (p10, p50, p90, y))
        out = np.zeros((len(frame), 4))
        pending: deque[tuple[int, float]] = deque()
        alpha = self.serving["alpha"]
        alpha_t = alpha                       # working miscoverage level; stays at alpha when aci_gamma == 0

        for i in range(len(frame)):
            while pending and pending[0][0] <= i - self.feedback_delay:
                j, applied = pending.popleft()
                bias.update(wings[j], y[j] - p50[j])
                conformal.add_scores(conformity_scores(p10[j] + applied, p90[j] + applied, y[j]))
                if self.aci_gamma:
                    # err = 1 when the real wait fell outside the range that was actually shown (eq. 2)
                    missed = bool(y_minutes[j] < out[j, 0] or y_minutes[j] > out[j, 2])
                    alpha_t = aci_update(alpha_t, alpha, self.aci_gamma, missed)
            b = bias.get(wings[i])
            if identity:
                low, mid, high, estimate = combine(p10[i], p50[i], p90[i], bias=b, q_hat=conformal.q_hat_at(alpha_t),
                                                   blend=self.serving["headline_blend"])
            else:
                lo, md, hi = self._shifted_range(p10[i], p50[i], p90[i], bias=b, q_hat=conformal.q_hat_at(alpha_t))
                low, mid, high, estimate = combine(lo, md, hi, blend=self.serving["headline_blend"])
            out[i] = (low, mid, high, estimate)
            pending.append((i, b))
        return pd.DataFrame(out, columns=["p10", "p50", "p90", "estimate"], index=frame.index)
