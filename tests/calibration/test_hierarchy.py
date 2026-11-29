"""S4b hierarchy (partial pooling with backoff): pure functions only. Every number here is hand-made for the tests."""

import math

import pytest

from opd.calibration.hierarchy import (
    LOCATION_LEVELS,
    SCALE_LEVELS,
    blended_margin,
    exact_move_scale,
    fold_residual,
    hierarchical_offset,
    level_keys,
    limit_total_move,
    robust_innovation,
    robust_residual,
    scale_chain_of,
    split_residual,
)
from opd.calibration.mondrian import POOLED_GROUP, clinic_group
from opd.calibration.shrinkage import clinic_unit

KAPPAS = [2.0, 4.0, 8.0]
KEYS = ["wing:W", "wd:W|D", "unit:S|W|D"]


# ------------------------------------------------------------------------------------------------------------- keys
def test_level_names():
    assert LOCATION_LEVELS == ("wing", "wd", "unit")
    assert SCALE_LEVELS == ("dwi", "wi", "i", "pooled")


def test_level_keys_in_support():
    keys = level_keys("S1", "New Wing", "General", False)
    assert keys["location"] == ["wing:New Wing", "wd:New Wing|General", "unit:S1|New Wing|General"]
    assert keys["scale"] == ["in|General|New Wing", "in|New Wing", "in", "__pooled__"]


def test_level_keys_out_of_support_and_compatibility_with_existing_keys():
    keys = level_keys("S1", "Main", "Paediatrics", True)
    assert keys["scale"] == ["out|Paediatrics|Main", "out|Main", "out", "__pooled__"]
    assert keys["location"][2] == "unit:" + clinic_unit("S1", "Main", "Paediatrics")
    assert keys["scale"][0] == "out|" + clinic_group("Paediatrics", "Main")
    assert keys["scale"][-1] == POOLED_GROUP


@pytest.mark.parametrize("site", [None, ""])
def test_level_keys_default_site(site):
    keys = level_keys(site, "Main", "General", False)
    assert keys["location"][2] == "unit:default|Main|General"
    assert level_keys(site, "Main", "General", False, default_site="north")["location"][2] == "unit:north|Main|General"


# ------------------------------------------------------------------------------------------------ robust residual
def test_robust_residual_clips_both_sides():
    assert robust_residual(5.0, 0.2, 3.0) == pytest.approx(0.6)
    assert robust_residual(-5.0, 0.2, 3.0) == pytest.approx(-0.6)
    assert robust_residual(0.5, 0.2, 3.0) == 0.5          # inside the bound: unchanged


# ------------------------------------------------------------------------------------------------ offsets
def test_hierarchical_offset_hand_computed():
    # (V4-4 C1: a level contributes only if n < its parent's n, so the wing has n=6 here, the wd n=4.)
    # wing: n=6, kappa=2 -> k=0.75, 0.75*0.4=0.3; wd: n=4 < 6, kappa=4 -> k=0.5, 0.5*0.2=0.1; unit unseen -> 0
    states = {"wing:W": (0.4, 6), "wd:W|D": (0.2, 4)}
    total, per_level = hierarchical_offset(states, KEYS, KAPPAS)
    assert per_level == pytest.approx([0.3, 0.1, 0.0])
    assert per_level[2] == 0.0
    assert total == pytest.approx(0.4)


def test_unseen_node_inherits_its_parents_exactly():
    parents = {"wing:W": (0.4, 2), "wd:W|D": (0.2, 4)}
    with_unseen_unit = hierarchical_offset(parents, KEYS, KAPPAS)
    parents_only = hierarchical_offset(parents, KEYS[:2], KAPPAS[:2])
    assert with_unseen_unit[0] == parents_only[0]
    # a unit stored with n = 0 behaves like a missing key even if its ewma is non-zero
    assert hierarchical_offset({**parents, "unit:S|W|D": (9.0, 0)}, KEYS, KAPPAS)[0] == parents_only[0]
    # nothing seen at all: exactly 0
    assert hierarchical_offset({}, KEYS, KAPPAS) == (0.0, [0.0, 0.0, 0.0])


def test_unit_with_data_adds_to_its_parents():
    # (V4-4 C1: n must fall going down the ladder, so wing n=12, wd n=10 (no residual information: m=0), unit n=8.)
    states = {"wing:W": (0.4, 12), "wd:W|D": (0.0, 10), "unit:S|W|D": (0.5, 8)}      # wing k = 12 / 14 -> 0.4 * 6/7; unit k = 8 / 16 = 0.5 -> 0.25
    total, per_level = hierarchical_offset(states, KEYS, KAPPAS)
    assert per_level == pytest.approx([0.4 * 6 / 7, 0.0, 0.25])
    assert total == pytest.approx(0.4 * 6 / 7 + 0.25)


def test_one_extreme_residual_at_n0_moves_the_offset_at_most_k1_c_sigma():
    sigma, c, kappa, lam = 0.2, 3.0, 1.0, 0.1
    state = fold_residual((0.0, 0), 5.0, sigma, c, lam)         # first outcome, weight 1: the clipped residual itself
    assert state == (pytest.approx(0.6), 1)
    k1 = 1.0 / (1.0 + kappa)                                    # n = 1, kappa = 1 -> 0.5
    total, _ = hierarchical_offset({"unit:S|W|D": state}, ["unit:S|W|D"], [kappa])
    assert total == pytest.approx(0.3)
    assert abs(total) <= k1 * c * sigma + 1e-12
    # the same for a huge negative residual
    low = fold_residual((0.0, 0), -1e6, sigma, c, lam)
    assert abs(hierarchical_offset({"u": low}, ["u"], [kappa])[0]) <= k1 * c * sigma + 1e-12


def test_fold_residual_counts_and_ewma():
    # n=1, lam=0.1 -> weight max(0.1, 1/2) = 0.5: 0.5*0.6 + 0.5*0.2 = 0.4
    assert fold_residual((0.6, 1), 0.2, 1.0, 3.0, 0.1) == (pytest.approx(0.4), 2)


# ------------------------------------------------------------------------------------------------ split residual
def test_split_residual_hand_computed_and_reconciles():
    total, offsets = 1.0, [0.3, 0.2, 0.1]
    parts = split_residual(total, offsets)
    assert parts == pytest.approx([1.0, 0.7, 0.5])
    before = 0.0
    for part, offset in zip(parts, offsets, strict=True):
        assert part + before == pytest.approx(total)             # own residual + the offsets before it = total
        before += offset


def test_split_residual_with_no_offsets_left_and_empty():
    assert split_residual(0.4, [0.0, 0.0, 0.0]) == [0.4, 0.4, 0.4]
    assert split_residual(0.4, []) == []


# ------------------------------------------------------------------------------------------------ blended margin
def test_blend_weight_is_zero_at_n0_half_at_kappa_and_tends_to_one():
    assert blended_margin([4.0, 2.0], [0, 500], 25.0) == 2.0     # n = 0: exactly the parent's margin
    assert blended_margin([4.0, 2.0], [25, 500], 25.0) == pytest.approx(3.0)      # w = 0.5
    assert blended_margin([4.0, 2.0], [75, 500], 25.0) == pytest.approx(3.5)      # w = 0.75
    assert blended_margin([4.0, 2.0], [10 ** 9, 500], 25.0) == pytest.approx(4.0)  # w -> 1


def test_blended_margin_chain_from_the_pooled_base_upward():
    # pooled 2; level 'i': w = 75/100 -> 0.75*4 + 0.25*2 = 3.5; finest: w = 25/50 -> 0.5*8 + 0.5*3.5 = 5.75
    assert blended_margin([8.0, 4.0, 2.0], [25, 75, 10 ** 6], 25.0) == pytest.approx(5.75)


def test_unseen_units_in_the_chain_return_the_parent_margin_exactly():
    assert blended_margin([8.0, 4.0, 2.0], [0, 75, 10], 25.0) == blended_margin([4.0, 2.0], [75, 10], 25.0)
    assert blended_margin([8.0, 4.0, 2.0], [0, 0, 10], 25.0) == 2.0
    assert blended_margin([3.3], [0], 25.0) == 3.3               # the pooled base alone, weight 1


# ------------------------------------------------------------------------------------------------ invalid input
@pytest.mark.parametrize("call", [
    lambda: blended_margin([], [], 25.0),
    lambda: blended_margin([1.0, 2.0], [1], 25.0),
    lambda: blended_margin([1.0, 2.0], [-1, 5], 25.0),
    lambda: blended_margin([1.0, 2.0], [1, 5], 0.0),
    lambda: blended_margin([1.0, 2.0], [1, 5], -3.0),
    lambda: blended_margin([1.0, math.nan], [1, 5], 25.0),
    lambda: blended_margin([math.nan, 2.0], [1, 5], 25.0),
    lambda: blended_margin([1.0, 2.0], [math.nan, 5], 25.0),
    lambda: blended_margin([1.0, 2.0], [1, 5], math.nan),
    lambda: hierarchical_offset({"a": (0.1, -1)}, ["a"], [1.0]),
    lambda: hierarchical_offset({"a": (0.1, 1)}, ["a"], [0.0]),
    lambda: hierarchical_offset({"a": (0.1, 1)}, ["a"], [-1.0]),
    lambda: hierarchical_offset({"a": (math.nan, 1)}, ["a"], [1.0]),
    lambda: hierarchical_offset({}, ["a", "b"], [1.0]),
    lambda: robust_residual(math.nan, 0.2, 3.0),
    lambda: robust_residual(1.0, math.nan, 3.0),
    lambda: robust_residual(1.0, -0.2, 3.0),
    lambda: robust_residual(1.0, 0.2, 0.0),
    lambda: split_residual(math.nan, [0.1]),
    lambda: split_residual(1.0, [math.nan]),
    lambda: fold_residual((0.0, -1), 0.1, 0.2, 3.0, 0.1),
])
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------------------------------ robust innovation (clip the pull)
def test_robust_innovation_clips_the_pull_not_the_residual():
    # estimate 0.5, residual 5: the pull is 4.5, clipped at 0.6 -> 1.1 (clipping the residual would give 0.6 and move it the other way)
    assert robust_innovation(0.5, 5.0, 0.6) == pytest.approx(1.1)
    assert robust_innovation(0.5, -5.0, 0.6) == pytest.approx(-0.1)
    assert robust_innovation(0.5, 0.7, 0.6) == pytest.approx(0.7)          # inside the bound: unchanged
    assert robust_innovation(0.5, 5.0, 0.0) == pytest.approx(0.5)          # bound 0: the estimate itself


def test_a_persistent_shift_is_still_tracked_at_a_bounded_rate():
    state, sigma, c, lam = (0.0, 0), 0.1, 3.0, 0.5                          # bound 0.3 per step; w = max(0.5, 1/(n+1))
    path = []
    for _ in range(4):
        state = fold_residual(state, 2.0, sigma, c, lam)                   # the shift (2.0) is far beyond the bound
        path.append(state[0])
    assert path == pytest.approx([0.3, 0.3 + 0.5 * 0.3, 0.45 + 0.5 * 0.3, 0.6 + 0.5 * 0.3])
    assert state[1] == 4 and path == sorted(path)                          # keeps moving towards the shift


def test_one_outlier_moves_an_estimate_by_at_most_w_times_the_bound():
    new = fold_residual((0.2, 10), 9.0, 0.1, 3.0, 0.1)                     # w = max(0.1, 1/11) = 0.1, b = 0.3
    assert new[0] - 0.2 == pytest.approx(0.1 * 0.3) and new[1] == 11
    new = fold_residual((0.2, 10), -9.0, 0.1, 3.0, 0.1)
    assert new[0] - 0.2 == pytest.approx(-0.1 * 0.3)


@pytest.mark.parametrize("call", [
    lambda: robust_innovation(0.0, 1.0, -0.1),
    lambda: robust_innovation(math.nan, 1.0, 0.1),
    lambda: robust_innovation(0.0, math.inf, 0.1),
    lambda: fold_residual((0.0, 0), 1.0, -0.1, 3.0, 0.1),
    lambda: fold_residual((0.0, 0), 1.0, 0.1, 0.0, 0.1),
])
def test_invalid_innovation_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------------------------------------ scale chain
def test_scale_chain_of_drops_the_department_then_the_wing_then_pools():
    assert scale_chain_of("in|General|New Wing") == ["in|General|New Wing", "in|New Wing", "in", POOLED_GROUP]
    assert scale_chain_of("out|Paediatrics|Main") == ["out|Paediatrics|Main", "out|Main", "out", POOLED_GROUP]
    assert scale_chain_of("in|New Wing") == ["in|New Wing", "in", POOLED_GROUP]
    assert scale_chain_of("out") == ["out", POOLED_GROUP]
    assert scale_chain_of(POOLED_GROUP) == [POOLED_GROUP]


def test_scale_chain_of_inverts_level_keys():
    for flag in (False, True):
        scale = level_keys("S", "Annexe", "General", flag)["scale"]
        assert scale_chain_of(scale[0]) == scale


# ------------------------------------------------------------------------------------ V4-4 C1: the duplicate-level rule
def test_c1_equal_n_levels_contribute_exactly_zero_and_the_coarsest_always_contributes():
    # n 5 / 5 / 5: wing k = 5/(5+2) = 5/7, 0.4 * 5/7 = 0.2857142857; wd and unit hold the wing's rows -> exactly 0.0
    states = {"wing:W": (0.4, 5), "wd:W|D": (0.2, 5), "unit:S|W|D": (0.1, 5)}
    total, per_level = hierarchical_offset(states, KEYS, KAPPAS)
    assert per_level[1] == 0.0 and per_level[2] == 0.0
    assert per_level[0] == pytest.approx(0.4 * 5 / 7)
    assert total == pytest.approx(0.4 * 5 / 7)
    # the coarsest level has no parent: it contributes even at n = 1, and a single-level ladder is the plain shrunk offset
    assert hierarchical_offset({"a": (0.5, 3)}, ["a"], [1.0]) == (pytest.approx(0.375), [pytest.approx(0.375)])   # 3/4 * 0.5
    assert hierarchical_offset({"wing:W": (0.4, 1)}, KEYS, KAPPAS)[0] == pytest.approx(0.4 * 1 / 3)


def test_c1_a_level_with_fewer_outcomes_than_its_parent_contributes():
    # n 5 / 3 / 3: wd 3 < 5 -> k = 3/7, 0.2 * 3/7 = 0.0857142857; unit 3 == wd 3 -> 0
    total, per_level = hierarchical_offset({"wing:W": (0.4, 5), "wd:W|D": (0.2, 3), "unit:S|W|D": (0.1, 3)}, KEYS, KAPPAS)
    assert per_level == pytest.approx([0.4 * 5 / 7, 0.2 * 3 / 7, 0.0])
    assert total == pytest.approx(0.4 * 5 / 7 + 0.2 * 3 / 7)
    # n 5 / 3 / 2: unit 2 < 3 -> k = 2 / (2 + 8) = 0.2, 0.1 * 0.2 = 0.02
    total, per_level = hierarchical_offset({"wing:W": (0.4, 5), "wd:W|D": (0.2, 3), "unit:S|W|D": (0.1, 2)}, KEYS, KAPPAS)
    assert per_level == pytest.approx([0.4 * 5 / 7, 0.2 * 3 / 7, 0.02])


def test_c1_a_level_with_more_outcomes_than_its_parent_also_contributes_zero():
    # not reachable from real data (a child never has more rows than its parent), but the rule says "(or greater)"
    _, per_level = hierarchical_offset({"wing:W": (0.4, 2), "wd:W|D": (0.2, 5)}, KEYS, KAPPAS)
    assert per_level[1] == 0.0


def test_c1_the_parent_is_the_next_coarser_level_even_when_that_level_has_n_zero():
    # wd never seen (n 0): the unit (n 3) is not below its parent's n (0), so it adds 0 as well; the wing still adds its own
    _, per_level = hierarchical_offset({"wing:W": (0.4, 5), "unit:S|W|D": (0.1, 3)}, KEYS, KAPPAS)
    assert per_level == pytest.approx([0.4 * 5 / 7, 0.0, 0.0])


def test_c1_a_level_that_adds_nothing_is_still_updated_by_feedback():
    # wd and unit sit at n = 5 = the wing's n, so they add 0, but one more outcome (residual 0.3; lam 0.1, so w = max(0.1, 1/6) = 1/6;
    # the pull is at most 0.2 < c sigma = 0.3) still moves their estimates: m + (0.3 - m) / 6
    start = {"wing:W": (0.4, 5), "wd:W|D": (0.2, 5), "unit:S|W|D": (0.1, 5)}
    after = {key: fold_residual(state, 0.3, 0.1, 3.0, 0.1) for key, state in start.items()}
    assert after["wing:W"] == (pytest.approx(0.4 - 0.1 / 6), 6)
    assert after["wd:W|D"] == (pytest.approx(0.2 + 0.1 / 6), 6)
    assert after["unit:S|W|D"] == (pytest.approx(0.1 + 0.2 / 6), 6)
    total, per_level = hierarchical_offset(after, KEYS, KAPPAS)           # n 6 / 6 / 6: still only the wing, k = 6/8
    assert per_level[1:] == [0.0, 0.0] and total == pytest.approx(0.75 * (0.4 - 0.1 / 6))


# ----------------------------------------------------------------------------------------- V4-4 C2: the total-move limiter
R_DECLARED, SIGMA_DECLARED, C_DECLARED = 0.6546527859653201, 0.09109657769764047, 3.0


def test_c2_the_declared_numbers():
    # k(1) = r / (1 + r) = 0.6546527859653201 / 1.6546527859653201 = 0.3956436; c sigma = 3 * 0.0910965777 = 0.2732897;
    # B = 0.3956436 * 0.2732897 = 0.1081253 (hand computation)
    k1 = 1.0 / (1.0 + 1.0 / R_DECLARED)
    assert k1 == pytest.approx(0.3956436, abs=1e-6)
    assert C_DECLARED * SIGMA_DECLARED == pytest.approx(0.2732897, abs=1e-6)
    assert k1 * C_DECLARED * SIGMA_DECLARED == pytest.approx(0.1081253, abs=1e-6)


def test_c2_a_change_within_the_bound_is_not_scaled():
    assert limit_total_move([0.10, 0.0, 0.0], [0.15, 0.0, 0.0], 0.108) == 1.0        # change 0.05
    assert limit_total_move([0.0], [0.108], 0.108) == 1.0                              # exactly the bound counts as within
    assert limit_total_move([0.0, 0.0], [-0.05, -0.05], 0.108) == 1.0                  # change -0.10


def test_c2_a_change_three_times_the_bound_is_scaled_by_a_third():
    assert limit_total_move([0.0, 0.0], [0.2, 0.1], 0.1) == pytest.approx(1.0 / 3.0)   # change 0.3, bound 0.1
    assert limit_total_move([0.0, 0.0], [-0.2, -0.1], 0.1) == pytest.approx(1.0 / 3.0)  # the sign does not matter
    assert limit_total_move([0.1, 0.1], [0.25, 0.25], 0.1) == pytest.approx(1.0 / 3.0)  # change = 0.3 from non-zero contributions


def test_c2_zero_change_and_zero_bound_are_safe():
    assert limit_total_move([0.1, 0.2], [0.1, 0.2], 0.1) == 1.0
    assert limit_total_move([], [], 0.1) == 1.0
    assert limit_total_move([0.0], [0.0], 0.0) == 1.0                                  # no change, no bound: no division by zero
    assert limit_total_move([0.0], [0.2], 0.0) == 0.0                                  # no room at all


def test_c2_opposite_signed_level_changes_net_out_before_the_comparison():
    # +0.30 and -0.25 net to +0.05 <= 0.1: nothing is scaled, although each level alone is above the bound
    assert limit_total_move([0.0, 0.0, 0.0], [0.30, -0.25, 0.0], 0.1) == 1.0
    # +0.40 and -0.10 net to +0.30: three times the bound
    assert limit_total_move([0.0, 0.0], [0.40, -0.10], 0.1) == pytest.approx(1.0 / 3.0)


@pytest.mark.parametrize("call", [
    lambda: limit_total_move([0.0], [0.0, 0.0], 0.1),
    lambda: limit_total_move([0.0], [0.1], -0.1),
    lambda: limit_total_move([0.0], [math.nan], 0.1),
    lambda: limit_total_move([0.0], [0.1], math.nan),
    lambda: exact_move_scale(0.0, 0.3, -0.1),
])
def test_c2_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


def test_c2_exact_scale_closes_the_remainder_that_the_growth_of_n_alone_causes():
    # total move t(s) = t0 + s (t1 - t0): t0 = 0.02, t1 = 0.30, bound 0.1 -> s = (0.1 - 0.02) / 0.28 = 2/7
    s = exact_move_scale(0.02, 0.30, 0.1)
    assert s == pytest.approx(2.0 / 7.0) and 0.02 + s * 0.28 == pytest.approx(0.1)
    assert exact_move_scale(-0.02, -0.30, 0.1) == pytest.approx(2.0 / 7.0)              # mirror image
    assert exact_move_scale(-0.05, 0.30, 0.1) == pytest.approx(0.15 / 0.35)             # the drift points the other way
    assert exact_move_scale(0.02, 0.09, 0.1) == 1.0                                     # within the bound
    assert exact_move_scale(0.12, 0.30, 0.1) == 0.0                                     # the growth of n alone is already past it
