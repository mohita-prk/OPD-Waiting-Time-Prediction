"""S4 shrinkage (unit offsets on the log scale): pure functions only. Every data set here is simulated or hand-made for the
tests; nothing describes a real clinic or hospital."""

import math

import numpy as np
import pytest

from opd.calibration.shrinkage import (
    apply_offset,
    apply_offset_minutes,
    clinic_unit,
    estimate_r,
    ewma_update,
    from_log,
    hospital_unit,
    log_residual,
    shrinkage_factor,
    to_log,
    unit_offset,
    variance_components,
)


def simulate(rng, n_units, tau, sigma, sizes):
    ids, values = [], []
    for u in range(n_units):
        n = int(sizes[u % len(sizes)])
        values.append(rng.normal(0.0, tau) + rng.normal(0.0, sigma, n))
        ids.extend([u] * n)
    return np.array(ids), np.concatenate(values)


# ------------------------------------------------------------------------------------------------ variance components
@pytest.mark.parametrize("tau, sigma", [(0.5, 1.0), (0.8, 1.0), (0.3, 0.6)])
def test_estimate_r_recovers_the_known_ratio_with_unbalanced_groups(tau, sigma):
    truth = tau ** 2 / sigma ** 2
    estimates = []
    for seed in range(5):
        ids, y = simulate(np.random.default_rng(seed), 400, tau, sigma, sizes=[3, 8, 20, 60, 5, 12])
        estimates.append(estimate_r(ids, y))
    assert float(np.mean(estimates)) == pytest.approx(truth, abs=0.06 * max(1.0, truth) + 0.02)
    assert all(e >= 0.0 for e in estimates)


def test_variance_components_report_their_pieces_and_n0_correction():
    ids, y = simulate(np.random.default_rng(0), 200, 0.5, 1.0, sizes=[2, 10, 30])
    comp = variance_components(ids, y)
    n_i = np.bincount(ids)
    assert comp["n_units"] == 200 and comp["n_residuals"] == len(y)
    assert comp["n0"] == pytest.approx((len(y) - np.sum(n_i ** 2) / len(y)) / 199)
    assert comp["r"] == pytest.approx(comp["tau2"] / comp["sigma2"]) and comp["sigma2"] == pytest.approx(comp["msw"])
    # balanced groups: n0 is exactly the group size
    balanced = variance_components(np.repeat(np.arange(50), 6), np.random.default_rng(1).normal(size=300))
    assert balanced["n0"] == pytest.approx(6.0)


def test_estimate_r_is_floored_at_zero_when_the_units_do_not_differ():
    rng = np.random.default_rng(3)
    ids = np.repeat(np.arange(300), 4)
    r = estimate_r(ids, rng.normal(0.0, 1.0, len(ids)))
    assert 0.0 <= r < 0.05
    # between-group variance estimate negative (identical group means) -> exactly 0
    identical = np.tile([1.0, -1.0, 1.0, -1.0], 40)
    assert estimate_r(np.repeat(np.arange(40), 4), identical) == 0.0


def test_estimate_r_refuses_data_it_cannot_use():
    with pytest.raises(ValueError):
        estimate_r(np.zeros(10), np.arange(10.0))                       # one unit
    with pytest.raises(ValueError):
        estimate_r(np.arange(10), np.arange(10.0))                      # one residual per unit: no within variance
    with pytest.raises(ValueError):
        estimate_r(np.arange(3), np.arange(4.0))                        # lengths differ


def test_estimate_r_ignores_non_finite_residuals():
    ids, y = simulate(np.random.default_rng(4), 100, 0.5, 1.0, sizes=[5, 9])
    base = estimate_r(ids, y)
    ids2, y2 = np.append(ids, 0), np.append(y, np.nan)
    assert estimate_r(ids2, y2) == pytest.approx(base)


# ------------------------------------------------------------------------------------------------------------ k and EWMA
def test_k_grows_from_zero_towards_one_and_is_zero_without_data_or_r():
    r = 0.59
    ks = [shrinkage_factor(n, r) for n in range(0, 200)]
    assert ks[0] == 0.0
    assert all(b > a for a, b in zip(ks, ks[1:], strict=False)) and ks[-1] < 1.0 and ks[-1] > 0.99
    assert shrinkage_factor(1, r) == pytest.approx(r / (r + 1))
    assert shrinkage_factor(10, 0.0) == 0.0
    assert shrinkage_factor(4, 0.25) == pytest.approx(0.5)               # n r = 1
    for bad in ((-1, 0.5), (3, -0.1), (3, math.inf), (3, math.nan)):
        with pytest.raises(ValueError):
            shrinkage_factor(*bad)


def test_ewma_first_outcome_is_the_residual_then_weight_lambda():
    assert ewma_update(0.0, 0, 0.8, 0.1) == pytest.approx(0.8)           # weight max(0.1, 1) = 1
    assert ewma_update(0.8, 1, 0.0, 0.1) == pytest.approx(0.4)           # weight 1/2
    assert ewma_update(0.4, 20, 1.4, 0.1) == pytest.approx(0.9 * 0.4 + 0.1 * 1.4)


def test_the_offset_is_k_times_the_ewma_and_exactly_zero_for_an_unseen_unit():
    assert unit_offset(0.7, 0, 0.59) == 0.0 and unit_offset(0.7, 5, 0.0) == 0.0
    assert unit_offset(0.7, 5, 0.59) == pytest.approx(shrinkage_factor(5, 0.59) * 0.7)
    assert unit_offset(-0.4, 50, 0.59) == pytest.approx(shrinkage_factor(50, 0.59) * -0.4)
    assert abs(unit_offset(-0.4, 50, 0.59)) < 0.4                       # shrunk towards zero


# ------------------------------------------------------------------------------------------------------------ the shift
def test_the_offset_is_multiplicative_on_the_minute_scale():
    minutes = np.array([10.0, 30.0, 90.0])
    for offset in (0.0, 0.4, -0.3):
        moved = apply_offset_minutes(minutes, offset)
        assert moved == pytest.approx((minutes + 1.0) * math.exp(offset) - 1.0)
    assert apply_offset_minutes(minutes, 0.0) == pytest.approx(minutes)
    ratio = (apply_offset_minutes(minutes, 0.4) + 1.0) / (minutes + 1.0)
    assert ratio == pytest.approx(math.exp(0.4))                          # the same factor for all three quantiles


def test_apply_offset_moves_all_three_log_quantiles_together_and_clips_at_zero_minutes():
    log_q = to_log([5.0, 20.0, 60.0])
    moved = apply_offset(log_q, 0.25)
    assert moved - log_q == pytest.approx(0.25) and list(moved) == sorted(moved)
    assert apply_offset(to_log([0.0, 1.0]), -5.0).tolist() == [0.0, 0.0]   # g >= 0: minutes never below 0
    assert from_log(moved) == pytest.approx(apply_offset_minutes([5.0, 20.0, 60.0], 0.25))
    per_row = apply_offset(np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]), np.array([[0.5], [-0.5]]))
    assert per_row[0].tolist() == [0.5, 1.5, 2.5] and per_row[1].tolist() == [0.0, 0.5, 1.5]


def test_log_residual_is_log_actual_minus_log_median_without_offset():
    assert log_residual(29.0, 9.0) == pytest.approx(math.log(30.0) - math.log(10.0))
    assert log_residual(0.0, 0.0) == 0.0


def test_unit_keys_are_defined_once_and_distinguish_site_wing_and_department():
    assert clinic_unit("North", "New Wing", "General") == "North|New Wing|General"
    assert clinic_unit(None, "New Wing", "General") == "default|New Wing|General"
    assert clinic_unit("", "A", "B", default_site="main") == "main|A|B"
    assert clinic_unit("N", "A", "B") != clinic_unit("N", "B", "A")
    assert hospital_unit(2019_101) == "2019101" and hospital_unit("2019:101") == "2019:101"
