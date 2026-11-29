"""V4 calibration (S2): multiplicative log-scale CQR, Mondrian (group-conditional) CQR with a pooled fallback, bounded ACI.

All data here are small synthetic, exchangeable draws made for the tests; nothing describes a real clinic or hospital.
"""

import numpy as np
import pytest

from opd.calibration.conformal import ConformalCQR, aci_update
from opd.calibration.mondrian import (
    GROUP,
    POOLED,
    POOLED_GROUP,
    LogCQR,
    MondrianCQR,
    bounded_aci_update,
    clinic_group,
    triage_group,
    v4_calibration_config,
)

ALPHA = 0.2
TOLERANCE = 0.04          # sampling noise allowed on a coverage estimate (n in the thousands)


def draw(rng, n, scale, sigma=0.8, shrink=0.6):
    """Waits are lognormal; the 'model' quantiles are deliberately too narrow (``shrink``) so calibration has work."""
    y = scale * np.exp(rng.normal(0.0, sigma, n))
    z10, z90 = -1.2816, 1.2816
    low = scale * np.exp(shrink * sigma * z10)
    high = scale * np.exp(shrink * sigma * z90)
    return np.full(n, low), np.full(n, high), y


def test_config_constants_are_the_registered_ones():
    cfg = v4_calibration_config()
    assert cfg["alpha"] == 0.2 and cfg["mondrian"]["min_group_n"] == 100
    assert cfg["aci"] == {"gamma": 0.05, "alpha_t_min": 0.02, "alpha_t_max": 0.5, "log_bound_hits": True}
    assert cfg["log_transform"]["offset"] == 1.0 and cfg["conformal_window"] == 300


# ----------------------------------------------------------------------------------------------------- LogCQR
def test_coverage_on_the_minute_scale_is_the_same_event_as_on_the_log_scale():
    rng = np.random.default_rng(1)
    lo_c, hi_c, y_c = draw(rng, 800, 30.0)
    cqr = LogCQR(ALPHA, window=10_000).fit(lo_c, hi_c, y_c)
    lo, hi, y = draw(rng, 3000, 30.0)
    lo = lo * np.exp(rng.normal(0, 0.2, len(lo)))              # vary the predictions so the ranges differ per row
    hi = hi * np.exp(rng.normal(0, 0.2, len(hi)))
    hi = np.maximum(hi, lo)
    q = cqr.q_hat
    lower, upper = cqr.interval(lo, hi)
    minute_scale = (y >= lower) & (y <= upper)
    log_scale = cqr.scores(lo, hi, y) <= q                      # score <= q  <=>  g(y) in [g(lo) - q, g(hi) + q]
    assert np.array_equal(minute_scale, log_scale)              # identical indicator, row by row
    assert minute_scale.mean() >= 1 - ALPHA - TOLERANCE


def test_calibration_set_coverage_is_at_least_the_target():
    rng = np.random.default_rng(2)
    lo, hi, y = draw(rng, 2000, 20.0)
    cqr = LogCQR(ALPHA, window=10_000).fit(lo[:1000], hi[:1000], y[:1000])
    lower, upper = cqr.interval(lo[1000:], hi[1000:])
    assert ((y[1000:] >= lower) & (y[1000:] <= upper)).mean() >= 1 - ALPHA - TOLERANCE


def test_the_range_is_multiplicative_doubling_the_quantiles_doubles_the_width():
    rng = np.random.default_rng(3)
    lo, hi, y = draw(rng, 600, 100.0)
    cqr = LogCQR(ALPHA, window=10_000).fit(lo, hi, y)
    l1, h1 = cqr.interval(np.array([100.0]), np.array([200.0]))
    l2, h2 = cqr.interval(np.array([200.0]), np.array([400.0]))
    assert (h2 - l2)[0] / (h1 - l1)[0] == pytest.approx(2.0, rel=0.05)
    # the V3 additive margin would give a width that grows by a constant, not by a factor
    additive = ConformalCQR(ALPHA, 10_000).fit(lo, hi, y)
    a1, b1 = additive.adjust([100.0], [200.0], minimum=0.0)
    a2, b2 = additive.adjust([200.0], [400.0], minimum=0.0)
    assert (b2 - a2)[0] / (b1 - a1)[0] != pytest.approx(2.0, rel=0.05)


def test_lower_bound_is_never_negative_and_is_not_clipped_at_one_minute():
    cqr = LogCQR(ALPHA, window=100)
    cqr.add_scores([5.0] * 50)                                  # a huge log margin
    lower, upper = cqr.interval(np.array([0.0, 0.4, -3.0]), np.array([2.0, 0.9, 1.0]))
    assert (lower >= 0).all() and (upper >= lower).all()
    assert lower.min() == 0.0
    cqr2 = LogCQR(ALPHA, window=100)
    cqr2.add_scores([0.0] * 50)
    lower2, _ = cqr2.interval(np.array([0.5]), np.array([3.0]))
    assert lower2[0] == pytest.approx(0.5)                      # V3 would have raised this to 1.0


def test_a_negative_margin_never_inverts_the_range():
    cqr = LogCQR(ALPHA, window=100)
    cqr.add_scores([-2.0] * 50)                                 # the model's own range was far too wide
    lower, upper = cqr.interval(np.array([10.0]), np.array([12.0]))
    assert upper[0] >= lower[0]


def test_no_scores_means_no_margin_and_negative_predictions_are_clipped_before_the_log():
    cqr = LogCQR()
    assert cqr.n == 0 and cqr.q_hat == 0.0
    lower, upper = cqr.interval(np.array([-5.0]), np.array([10.0]))
    assert lower[0] == 0.0 and upper[0] == pytest.approx(10.0)


def test_window_keeps_only_the_newest_scores_and_update_adds_one():
    cqr = LogCQR(ALPHA, window=5)
    cqr.add_scores(range(20))
    assert cqr.n == 5 and cqr.q_hat == pytest.approx(19.0)
    cqr.update(10.0, 20.0, 10.0)
    assert cqr.n == 5


def test_alpha_t_working_level_picks_the_quantile():
    cqr = LogCQR(ALPHA, window=1000)
    cqr.add_scores(np.linspace(-1, 1, 500))
    assert cqr.q_hat_at(0.5) < cqr.q_hat_at(0.2) < cqr.q_hat_at(0.05)
    assert cqr.q_hat_at(0.0) == pytest.approx(1.0) and cqr.q_hat_at(1.0) == pytest.approx(-1.0)


def test_offset_must_be_positive():
    with pytest.raises(ValueError):
        LogCQR(offset=0.0)


# --------------------------------------------------------------------------------------------------- MondrianCQR
def three_groups(seed=4, sizes=(2500, 2500, 2500), scales=(8.0, 30.0, 90.0), sigmas=(0.5, 0.8, 1.2)):
    rng = np.random.default_rng(seed)
    lows, highs, ys, keys = [], [], [], []
    for name, n, scale, sigma in zip("ABC", sizes, scales, sigmas, strict=True):
        lo, hi, y = draw(rng, n, scale, sigma)
        lows.append(lo)
        highs.append(hi)
        ys.append(y)
        keys += [name] * n
    return np.concatenate(lows), np.concatenate(highs), np.concatenate(ys), np.array(keys)


def test_each_group_with_enough_scores_reaches_the_target_coverage():
    low, high, y, keys = three_groups()
    rng = np.random.default_rng(5)
    order = rng.permutation(len(y))
    cal, test = order[: len(y) // 2], order[len(y) // 2:]
    mondrian = MondrianCQR(ALPHA, window=100_000, min_group_n=100).fit(low[cal], high[cal], y[cal], keys[cal])
    lower, upper, paths = mondrian.interval(low[test], high[test], keys[test])
    assert set(paths) == {GROUP}
    inside = (y[test] >= lower) & (y[test] <= upper)
    for name in "ABC":
        mask = keys[test] == name
        assert mask.sum() >= 100
        assert inside[mask].mean() >= 1 - ALPHA - TOLERANCE, name


def test_a_pooled_margin_alone_misses_the_target_in_the_noisy_group():
    """Why groups matter: groups with different spreads cannot all be covered by one margin."""
    low, high, y, keys = three_groups(seed=6)
    order = np.random.default_rng(7).permutation(len(y))
    cal, test = order[: len(y) // 2], order[len(y) // 2:]
    pooled = LogCQR(ALPHA, window=100_000).fit(low[cal], high[cal], y[cal])
    lower, upper = pooled.interval(low[test], high[test])
    inside = (y[test] >= lower) & (y[test] <= upper)
    by_group = [inside[keys[test] == g].mean() for g in "ABC"]
    assert min(by_group) < 1 - ALPHA - TOLERANCE                # the group with the widest spread is under-covered
    mondrian = MondrianCQR(ALPHA, window=100_000, min_group_n=100).fit(low[cal], high[cal], y[cal], keys[cal])
    lo2, hi2, _ = mondrian.interval(low[test], high[test], keys[test])
    inside2 = (y[test] >= lo2) & (y[test] <= hi2)
    assert min(inside2[keys[test] == g].mean() for g in "ABC") >= 1 - ALPHA - TOLERANCE


def test_a_small_group_uses_the_pooled_margin_and_says_so():
    low, high, y, keys = three_groups(sizes=(600, 600, 40))
    mondrian = MondrianCQR(ALPHA, window=100_000, min_group_n=100).fit(low, high, y, keys)
    assert mondrian.n_group("C") == 40 and mondrian.path("C") == POOLED and mondrian.path("A") == GROUP
    q_c, path_c = mondrian.margin("C")
    assert path_c == POOLED and q_c == mondrian.pooled.q_hat
    q_a, path_a = mondrian.margin("A")
    assert path_a == GROUP and q_a == mondrian.groups["A"].q_hat
    lower, upper, paths = mondrian.interval(np.array([10.0, 10.0]), np.array([30.0, 30.0]), ["A", "C"])
    assert paths == [GROUP, POOLED]


def test_an_unseen_group_uses_the_pooled_margin():
    low, high, y, keys = three_groups(sizes=(300, 300, 300))
    mondrian = MondrianCQR(ALPHA, window=100_000, min_group_n=100).fit(low, high, y, keys)
    assert mondrian.n_group("never-seen") == 0 and mondrian.path("never-seen") == POOLED
    lower, upper, paths = mondrian.interval(np.array([10.0]), np.array([30.0]), "never-seen")
    pooled_lower, pooled_upper = mondrian.pooled.interval(np.array([10.0]), np.array([30.0]))
    assert paths == [POOLED] and lower[0] == pooled_lower[0] and upper[0] == pooled_upper[0]


def test_a_group_crosses_to_the_group_path_at_exactly_min_group_n():
    mondrian = MondrianCQR(ALPHA, window=1000, min_group_n=100)
    mondrian.add_scores(np.zeros(99), ["g"] * 99)
    assert mondrian.path("g") == POOLED
    mondrian.update(5.0, 9.0, 6.0, "g")
    assert mondrian.n_group("g") == 100 and mondrian.path("g") == GROUP


def test_scores_without_groups_feed_the_pooled_level_only():
    mondrian = MondrianCQR(ALPHA, window=1000, min_group_n=100)
    mondrian.add_scores(np.arange(150, dtype=float), None)
    assert mondrian.pooled.n == 150 and mondrian.groups == {}


def test_mismatched_group_keys_are_refused():
    with pytest.raises(ValueError):
        MondrianCQR().add_scores([1.0, 2.0], ["a"])


def test_group_aci_levels_change_only_that_groups_margin():
    low, high, y, keys = three_groups(sizes=(400, 400, 400))
    mondrian = MondrianCQR(ALPHA, window=100_000, min_group_n=100).fit(low, high, y, keys)
    base = mondrian.interval(np.array([20.0]), np.array([50.0]), "B")
    tighter = mondrian.interval(np.array([20.0]), np.array([50.0]), "B", alpha_groups={"B": 0.4})
    wider = mondrian.interval(np.array([20.0]), np.array([50.0]), "B", alpha_groups={"B": 0.05})
    assert (tighter[1] - tighter[0])[0] < (base[1] - base[0])[0] < (wider[1] - wider[0])[0]
    other = mondrian.interval(np.array([20.0]), np.array([50.0]), "A", alpha_groups={"B": 0.05})
    assert other[0][0] == mondrian.interval(np.array([20.0]), np.array([50.0]), "A")[0][0]


def test_group_helpers():
    assert triage_group(3.0) == "3" and triage_group(0) == "0" and triage_group(float("nan")) == "unknown"
    assert triage_group(None) == "unknown" and triage_group("x") == "unknown"
    assert clinic_group("General", "New Wing") == "General|New Wing"


# ------------------------------------------------------------------------------------------------ bounded ACI
def test_bounded_aci_matches_aci_update_inside_the_bounds():
    new, hit = bounded_aci_update(0.2, 0.2, 0.05, False)
    assert new == pytest.approx(aci_update(0.2, 0.2, 0.05, False)) and hit is False


def test_alpha_t_stays_inside_the_bounds_and_bound_hits_are_counted():
    alpha_t, hits = 0.2, 0
    for _ in range(100):                                        # a run of misses drives alpha_t down
        alpha_t, hit = bounded_aci_update(alpha_t, 0.2, 0.05, True, alpha_t_min=0.02, alpha_t_max=0.5)
        hits += hit
        assert 0.02 <= alpha_t <= 0.5
    assert alpha_t == pytest.approx(0.02) and hits > 90
    for _ in range(2000):                                       # a long run of hits drives it up to the other bound
        alpha_t, hit = bounded_aci_update(alpha_t, 0.2, 0.05, False)
        hits += hit
        assert 0.02 <= alpha_t <= 0.5
    assert alpha_t == pytest.approx(0.5)
    assert aci_update(0.02, 0.2, 0.05, True) < 0.02             # unbounded ACI would have left the bound
    assert hits > 100


def test_bounds_must_be_ordered():
    with pytest.raises(ValueError):
        bounded_aci_update(0.2, 0.2, 0.05, True, alpha_t_min=0.5, alpha_t_max=0.02)


def test_aci_keeps_long_run_coverage_with_the_bounds_in_place():
    """Gibbs & Candes: the long-run miss rate is held near alpha even when the data drift; the bounds do not break it."""
    rng = np.random.default_rng(8)
    cqr = LogCQR(ALPHA, window=300)
    lo, hi, y = draw(rng, 200, 20.0)
    cqr.add_scores(cqr.scores(lo, hi, y))
    alpha_t, missed = ALPHA, []
    for i in range(3000):
        scale = 20.0 if i < 1500 else 45.0                      # a level shift half way
        lo_i, hi_i, y_i = draw(rng, 1, scale, shrink=0.6)
        lo_i, hi_i = lo_i * 20.0 / scale, hi_i * 20.0 / scale   # the model does not know about the shift
        lower, upper = cqr.interval(lo_i, hi_i, alpha_t)
        miss = bool(not (lower[0] <= y_i[0] <= upper[0]))
        missed.append(miss)
        alpha_t, _ = bounded_aci_update(alpha_t, ALPHA, 0.05, miss)
        cqr.update(float(lo_i[0]), float(hi_i[0]), float(y_i[0]))
    assert np.mean(missed) <= ALPHA + 0.06


# ------------------------------------------------------------------------------------------------ margin_chain (hierarchy)
def chain_calibrator(min_group_n=100):
    """Constant scores make every level's q_hat exactly its value: pooled 2 (n 500), 'in' 4 (n 75), 'in|W' 8 (n 25)."""
    mondrian = MondrianCQR(ALPHA, window=1000, min_group_n=min_group_n)
    mondrian.pooled.add_scores(np.full(500, 2.0))
    mondrian._group("in").add_scores(np.full(75, 4.0))
    mondrian._group("in|W").add_scores(np.full(25, 8.0))
    return mondrian


def test_margin_chain_blends_from_the_pooled_base_upward_and_an_unseen_finest_key_inherits_its_parent():
    mondrian = chain_calibrator()
    keys = ["in|D|W", "in|W", "in", POOLED_GROUP]
    # 'in': w = 75/100 -> 0.75*4 + 0.25*2 = 3.5; 'in|W': w = 25/50 -> 0.5*8 + 0.5*3.5 = 5.75; 'in|D|W' unseen: weight 0
    q, path = mondrian.margin_chain(keys, None, kappa_s=25.0)
    assert q == pytest.approx(5.75) and path == POOLED
    assert mondrian.margin_chain(keys[1:], None, kappa_s=25.0)[0] == pytest.approx(q)       # the parent's own margin, exactly
    assert mondrian.margin_chain([POOLED_GROUP])[0] == 2.0 and mondrian.margin_chain(["in", POOLED_GROUP], None, 25.0)[0] == pytest.approx(3.5)


def test_margin_chain_label_follows_the_finest_level_count_and_every_level_uses_the_same_alpha_t():
    mondrian = chain_calibrator(min_group_n=100)
    mondrian._group("in|D|W").add_scores(np.full(100, 12.0))
    keys = ["in|D|W", "in|W", "in", POOLED_GROUP]
    q, path = mondrian.margin_chain(keys, None, kappa_s=25.0)
    assert path == GROUP and q == pytest.approx(0.8 * 12.0 + 0.2 * 5.75)                    # w = 100/125 = 0.8
    # ACI level: a different alpha_t picks the quantile of EVERY level; constant scores give the same numbers
    assert mondrian.margin_chain(keys, 0.05, kappa_s=25.0)[0] == pytest.approx(q)
    # with spread-out scores alpha_t matters: n = 5 scores 1..5 -> alpha_t 0.2 gives a larger quantile than alpha_t 0.9
    spread = MondrianCQR(ALPHA, window=1000, min_group_n=1)
    spread.pooled.add_scores([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spread.margin_chain([POOLED_GROUP], 0.05)[0] > spread.margin_chain([POOLED_GROUP], 0.9)[0]


def test_margin_chain_q_max_none_is_unchanged_and_a_cap_above_every_level_changes_nothing():
    mondrian = chain_calibrator()
    keys = ["in|D|W", "in|W", "in", POOLED_GROUP]
    assert mondrian.margin_chain(keys, None, 25.0, q_max=None)[0] == mondrian.margin_chain(keys, None, 25.0)[0] == pytest.approx(5.75)
    assert mondrian.margin_chain(keys, None, 25.0, q_max=100.0)[0] == pytest.approx(5.75)


def test_margin_chain_q_max_caps_every_level_before_blending():
    big = MondrianCQR(ALPHA, window=1000, min_group_n=100)
    big.pooled.add_scores(np.full(500, 3.0))
    big._group("in").add_scores(np.full(500, 3.0))
    # every level has a large n and a q of 3.0; capped at 0.3 each, the blend of 0.3 and 0.3 is exactly 0.3
    assert big.margin_chain(["in", POOLED_GROUP], None, 25.0, q_max=0.3)[0] == pytest.approx(0.3, abs=1e-15)
    assert big.margin_chain([POOLED_GROUP], None, 25.0, q_max=0.3)[0] == 0.3


def test_margin_chain_q_max_applies_per_level_and_an_unseen_level_returns_its_capped_parent():
    mondrian = chain_calibrator()                                     # pooled 2 (n 500), 'in' 4 (n 75), 'in|W' 8 (n 25)
    keys = ["in|D|W", "in|W", "in", POOLED_GROUP]
    # cap 3: pooled 2, 'in' 3, 'in|W' 3. 'in': 0.75*3 + 0.25*2 = 2.75; 'in|W': 0.5*3 + 0.5*2.75 = 2.875; unseen 'in|D|W': weight 0
    q, _ = mondrian.margin_chain(keys, None, 25.0, q_max=3.0)
    assert q == pytest.approx(2.875)
    assert mondrian.margin_chain(keys[1:], None, 25.0, q_max=3.0)[0] == pytest.approx(q)       # the parent's capped q, exactly
    # cap 1: every level (2, 4, 8) is above 1, so every level is 1.0 and so is the blend
    assert mondrian.margin_chain(keys, None, 25.0, q_max=1.0)[0] == pytest.approx(1.0)


def test_interval_at_margin_is_what_interval_uses():
    log = LogCQR(ALPHA, 1000)
    log.add_scores([0.5, 0.7, 0.9])
    lo, hi = log.interval(np.array([10.0]), np.array([30.0]), 0.3)
    lo2, hi2 = log.interval_at_margin(np.array([10.0]), np.array([30.0]), log.q_hat_at(0.3))
    assert lo[0] == lo2[0] and hi[0] == hi2[0]
    lo3, hi3 = log.interval_at_margin(np.array([10.0]), np.array([10.0]), -5.0)           # a negative margin collapses to the midpoint
    assert lo3[0] == hi3[0]
