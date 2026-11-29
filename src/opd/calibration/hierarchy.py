"""V4 hierarchy (S4b): partial pooling with backoff for the offset (location) and the margin (scale). Pure functions only.

The pattern in plain words. Every per-group number we learn online (a log offset, a conformal margin) lives on a ladder
of groups from broad to narrow. A narrow group (one unit) has little data, so it does not trust its own estimate fully: it
trusts it by the weight n / (n + kappa) and gives the rest to its parent. A group never seen has n = 0, so its weight is
exactly 0 and it simply inherits its parents' value (never 0 and never a guess). Each residual's influence is also bounded
(clipped at c times the level's scale), so one extreme outcome cannot take over an estimate.

Location (log scale, ``shrinkage.to_log``). Levels run coarse to fine, ``LOCATION_LEVELS = ("wing", "wd", "unit")``:

    wing:W        wd:W|D        unit:S|W|D          (S site, W wing, D department)

The offsets ADD: total = sum_l k_l m_l with k_l = n_l / (n_l + kappa_l) (= ``shrinkage_factor(n_l, 1 / kappa_l)``; kappa_l = 1 / r_l).
Fitting is sequential: level l learns what the levels BEFORE it leave unexplained (``split_residual``), clipped by
its INNOVATION clipped by ``robust_innovation`` and folded with ``ewma_update`` (``fold_residual``; ``robust_residual`` clips the residual itself). Key mapping: the ``unit:`` key is
``"unit:" + shrinkage.clinic_unit(site, wing, dept)`` exactly, so the unit part of the key is the existing unit id. Note the
two department/wing orders: ``wd:`` is ``wing|dept`` (reads coarse to fine) while the scale group, being ``mondrian.clinic_group``,
is ``dept|wing``; both are kept as they are in the code they must match.

Scale (conformal margin). Levels run fine to coarse, ``SCALE_LEVELS = ("dwi", "wi", "i", "pooled")``, where ``i`` is the
support stratum ``in`` or ``out`` (is the request inside the training range?), ``w`` the wing and ``d`` the department:

    {in|out}|D|W      {in|out}|W      {in|out}      pooled (= ``mondrian.POOLED_GROUP``)

The finest key is the support flag + ``mondrian.clinic_group(D, W)``. ``blended_margin`` goes from the pooled margin
upward: q = w q_own + (1 - w) q_parent with w = n / (n + kappa_s); a level with n = 0 returns its parent's margin exactly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from opd.calibration.mondrian import POOLED_GROUP, clinic_group
from opd.calibration.shrinkage import clinic_unit, ewma_update, shrinkage_factor

LOCATION_LEVELS = ("wing", "wd", "unit")          # coarse to fine
SCALE_LEVELS = ("dwi", "wi", "i", "pooled")       # fine to coarse: dept|wing|support, wing|support, support, pooled
SUPPORT_IN, SUPPORT_OUT = "in", "out"

State = tuple[float, int]                          # (ewma on the log scale, n outcomes folded in)
_MISSING: State = (0.0, 0)


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


# ------------------------------------------------------------------------------------------------------------- keys
def level_keys(site: str | None, wing: str, dept: str, out_of_support: bool,
               default_site: str = "default") -> dict[str, list[str]]:
    """Keys of one request. ``location`` is coarse to fine, ``scale`` fine to coarse (see the module docstring)."""
    flag = SUPPORT_OUT if out_of_support else SUPPORT_IN
    return {
        "location": [f"wing:{wing}", f"wd:{wing}|{dept}", f"unit:{clinic_unit(site, wing, dept, default_site)}"],
        "scale": [f"{flag}|{clinic_group(dept, wing)}", f"{flag}|{wing}", flag, POOLED_GROUP],
    }


def scale_chain_of(finest_key: str) -> list[str]:
    """The scale keys a score with this finest key belongs to, fine to coarse (pure; the inverse of the key layout).

    ``'in|D|W' -> ['in|D|W', 'in|W', 'in', POOLED_GROUP]``; ``'in|W' -> ['in|W', 'in', POOLED_GROUP]``; ``'in' -> ['in',
    POOLED_GROUP]``; ``POOLED_GROUP -> [POOLED_GROUP]``. The parent of ``flag|D|W`` drops the department (first part after
    the flag), so the wing is the LAST part (``clinic_group`` is ``dept|wing``).
    """
    if finest_key == POOLED_GROUP:
        return [POOLED_GROUP]
    parts = finest_key.split("|")
    flag = parts[0]
    chain = [finest_key]
    if len(parts) > 2:
        chain.append(f"{flag}|{parts[-1]}")
    if len(parts) > 1:
        chain.append(flag)
    chain.append(POOLED_GROUP)
    return list(dict.fromkeys(chain))


# ------------------------------------------------------------------------------------------------------- location
def robust_residual(r: float, scale: float, c: float) -> float:
    """clip(r, -c*scale, +c*scale): the bounded influence of one outcome (Huber-type). Needs scale >= 0 and c > 0."""
    r, scale, c = _finite(r, "r"), _finite(scale, "scale"), _finite(c, "c")
    if scale < 0 or c <= 0:
        raise ValueError("need scale >= 0 and c > 0")
    bound = c * scale
    return float(np.clip(r, -bound, bound))


def robust_innovation(value: float, residual: float, bound: float) -> float:
    """``value + clip(residual - value, -bound, +bound)``: the residual with its INNOVATION clipped (needs bound >= 0).

    The estimate ``value`` is where the level already is; ``residual - value`` is how far this outcome pulls it. Only that
    pull is bounded, so one outlier moves the estimate by at most ``w * bound`` (w the EWMA weight), while a persistent
    shift is still followed (the estimate walks to it at a bounded rate).
    """
    value, residual, bound = _finite(value, "value"), _finite(residual, "residual"), _finite(bound, "bound")
    if bound < 0:
        raise ValueError("need bound >= 0")
    return float(value + np.clip(residual - value, -bound, bound))


def fold_residual(state: State, residual: float, sigma: float, c: float, lam: float) -> State:
    """One level's online step: clip the innovation at ``c * sigma`` (``robust_innovation``) and fold it in
    (``ewma_update``), i.e. ``m_new = m + w * clip(r - m, -b, +b)`` with w = max(lam, 1/(n+1)) and b = c * sigma.
    Returns ``(ewma, n + 1)``. Needs sigma >= 0 and c > 0."""
    value, n = state
    if n < 0:
        raise ValueError("n must be >= 0")
    sigma, c = _finite(sigma, "sigma"), _finite(c, "c")
    if sigma < 0 or c <= 0:
        raise ValueError("need sigma >= 0 and c > 0")
    return ewma_update(value, int(n), robust_innovation(value, residual, c * sigma), lam), int(n) + 1


def hierarchical_offset(states: Mapping[str, State], keys: Sequence[str], kappas: Sequence[float]
                        ) -> tuple[float, list[float]]:
    """``(total_log_offset, per_level)`` for ``keys`` (coarse to fine) with one kappa per level.

    ``states`` maps key -> (ewma, n). A missing key is (0.0, 0): k = 0, so it contributes exactly 0.0 and the node
    inherits its parents. offset_l = k_l m_l with k_l = n_l / (n_l + kappa_l); total = sum of the offsets.

    Duplicate-level rule (Amendment V4-4, C1): a level contributes only if ``n_l < n_parent``, where ``n_parent`` is the n of
    the next COARSER level in ``keys`` (the coarsest level has no parent and always contributes). A level that holds as many
    outcomes as its parent holds the same rows (no new evidence), so it contributes exactly 0.0 (also in ``per_level``); its
    own state is still updated by feedback. The returned values are the ones to log at prediction time, so ``split_residual``
    at feedback stays consistent with what was applied.
    """
    if len(keys) != len(kappas):
        raise ValueError("one kappa per level is required")
    per_level: list[float] = []
    n_parent: int | None = None
    for key, kappa in zip(keys, kappas, strict=True):
        kappa = _finite(kappa, "kappa")
        if kappa <= 0:
            raise ValueError("kappa must be > 0")
        ewma, n = states.get(key, _MISSING)
        ewma = _finite(ewma, "ewma")
        if n < 0:
            raise ValueError("n must be >= 0")
        contributes = n > 0 and (n_parent is None or n < n_parent)
        per_level.append(shrinkage_factor(n, 1.0 / kappa) * ewma if contributes else 0.0)
        n_parent = n
    return float(sum(per_level)), per_level


def limit_total_move(contribs_before: Sequence[float], contribs_after: Sequence[float], bound: float) -> float:
    """Total-move limiter (Amendment V4-4, C2): the scale in (0, 1] to apply to EVERY level's update.

    ``contribs_*`` are each level's contribution to the total log offset (``hierarchical_offset`` per_level) before and after
    the candidate update. The change of the TOTAL is ``sum(after) - sum(before)`` (opposite-signed level changes net out
    first). Within ``bound`` (|change| <= bound): 1.0. Otherwise ``bound / |change|``, so the scaled total move is exactly
    ``bound``. A zero change, or a zero bound, is safe (1.0 resp. 0.0 and never a division by zero). Needs equal lengths,
    finite numbers and ``bound >= 0``."""
    if len(contribs_before) != len(contribs_after):
        raise ValueError("contribs_before and contribs_after must have the same length")
    bound = _finite(bound, "bound")
    if bound < 0:
        raise ValueError("bound must be >= 0")
    change = (math.fsum(_finite(a, "contrib") for a in contribs_after)
              - math.fsum(_finite(b, "contrib") for b in contribs_before))
    if abs(change) <= bound:
        return 1.0
    return bound / abs(change)


def exact_move_scale(move_at_zero: float, move_at_one: float, bound: float) -> float:
    """The largest scale s in [0, 1] with ``|t0 + s (t1 - t0)| <= bound``, for a total move that is AFFINE in s.

    Scaling only the update of m (the n still grows) moves the total by ``t(s) = t0 + s (t1 - t0)``: ``t0`` is what the growth
    of n alone does (k' m - k m), ``t1`` the unscaled candidate. ``limit_total_move`` assumes t0 = 0 (exact for a level at
    n = 0); this closes the small remainder otherwise. If even t0 is beyond the bound, 0.0 (the least that can be done)."""
    t0, t1, bound = _finite(move_at_zero, "t0"), _finite(move_at_one, "t1"), _finite(bound, "bound")
    if bound < 0:
        raise ValueError("bound must be >= 0")
    if abs(t1) <= bound:
        return 1.0
    if abs(t0) >= bound:
        return 0.0
    target = bound if t1 > 0 else -bound
    return float(min(max((target - t0) / (t1 - t0), 0.0), 1.0))


def split_residual(total_residual: float, per_level_offsets_used: Sequence[float]) -> list[float]:
    """Each level's own residual under sequential fitting (coarse to fine).

    Level l learns ``total_residual - sum(offsets of levels before l)``: out[0] = total, out[l] = total - sum_{j<l} offsets[j].
    Reconciliation: ``out[l] + sum_{j<l} offsets[j] == total_residual`` for every l (the residuals themselves do NOT sum to
    the total; the last one plus all earlier offsets does). ``per_level_offsets_used`` are the offsets logged at prediction time.
    """
    total = _finite(total_residual, "total_residual")
    out: list[float] = []
    before = 0.0
    for offset in per_level_offsets_used:
        out.append(total - before)
        before += _finite(offset, "offset")
    return out


# ---------------------------------------------------------------------------------------------------------- scale
def blended_margin(chain_q: Sequence[float], chain_n: Sequence[int | float], kappa_s: float) -> float:
    """Blend a conformal margin chain given fine to coarse (the last entry is the pooled base, weight 1).

    From the coarsest upward: q = w q_own + (1 - w) q_parent, w = n / (n + kappa_s); n = 0 returns the parent's q exactly.
    """
    if len(chain_q) == 0 or len(chain_q) != len(chain_n):
        raise ValueError("need a non-empty chain with one n per margin")
    kappa_s = _finite(kappa_s, "kappa_s")
    if kappa_s <= 0:
        raise ValueError("kappa_s must be > 0")
    qs = [_finite(q, "q") for q in chain_q]
    ns = [_finite(n, "n") for n in chain_n]
    if any(n < 0 for n in ns):
        raise ValueError("n must be >= 0")
    q = qs[-1]
    for q_own, n in zip(reversed(qs[:-1]), reversed(ns[:-1]), strict=True):
        w = n / (n + kappa_s)
        q = w * q_own + (1.0 - w) * q
    return float(q)
