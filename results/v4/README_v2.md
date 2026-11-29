# V4 calibration check, V2 (Amendment V4-1): cross-conformal calibration and S2-diag

**REAL DATA: US emergency departments, CDC NHAMCS 2019, development data (not an Indian outpatient clinic, not any specific hospital)**

Development data only: NHAMCS 2019, 16369 visits with a recorded wait, 195 hospitals. The sealed final-test years (2020-2022) and `synth_v2` are not used. Nothing here describes an Indian outpatient clinic. Generated from `calibration_check_v2.json` only; nothing was tuned (values come from `config/v4/*.yaml`). The V1 files (`calibration_check.json`, `README.md`) are kept unchanged for comparison.

Every confidence interval in this file is a hospital-cluster bootstrap (10000 resamples, seed 20261128) and is **conditional on the fitted calibration draw**: it resamples test hospitals only and understates the uncertainty that comes from which hospitals calibrated.

## Verdict against protocol section 7.4

**V1 check verdict against 7.4: NOT MET (3 of 3)**. Numbers (V1, 25% hold-out, (c) MondrianCQR by triage): worst triage-group coverage 0.744 (threshold >= 0.75, NOT MET); marginal coverage 0.775 (band [0.78, 0.85], NOT MET); share of hospitals below 0.6 coverage 14.9% (threshold <= 10.0%, NOT MET). The V1 stage flag, which left out the hospital criterion, is not used here. That the S4 unit offsets would repair the hospital criterion is a hypothesis, not a result.

Section 7.4's reference values (C1 0.122, B0 0.103; worst triage group 0.653 and 0.785) exclude the 39 V3 final hospitals and are **not comparable** with the 195-hospital numbers of this check.

V2 verdict against 7.4, per arm (criteria: worst triage group >= 0.75 for groups with n >= 100; share of hospitals below 0.60 <= 0.10; marginal coverage in [0.78, 0.85]). "NOT MET (k of 3)" means k of the three criteria failed.

| arm | worst triage group | hospitals below 0.60 | marginal coverage | verdict |
|---|---|---|---|---|
| (a) V3 additive CQR, 25% hold-out | 0.700 (triage 7, n = 613): NOT MET | 20.0%: NOT MET | 0.773: NOT MET | **NOT MET (3 of 3)** |
| (b) pooled LogCQR, 25% hold-out | 0.744 (triage 0, n = 581): NOT MET | 16.9%: NOT MET | 0.772: NOT MET | **NOT MET (3 of 3)** |
| (c) MondrianCQR by triage, 25% hold-out | 0.744 (triage 7, n = 613): NOT MET | 14.9%: NOT MET | 0.775: NOT MET | **NOT MET (3 of 3)** |
| (d) pooled LogCQR, cross-conformal | 0.767 (triage 7, n = 613): MET | 11.8%: NOT MET | 0.816: MET | **NOT MET (1 of 3)** |
| (d) MondrianCQR by triage, cross-conformal | 0.799 (triage 7, n = 613): MET | 12.3%: NOT MET | 0.815: MET | **NOT MET (1 of 3)** |

Stage-level accepted flag (all three criteria; a cross-conformal arm (d) must meet them): **NOT ACCEPTED**. Per arm: (a) no, (b) no, (c) no, (d) pooled no, (d) Mondrian no.

## Side by side: marginal coverage, width, interval score

| arm | marginal coverage [95% CI, hospital-cluster bootstrap, conditional on the fitted calibration draw] | missed below | missed above | mean width min | mean width ratio vs (a) | interval score, lower is better [95% CI, hospital-cluster bootstrap, conditional on the fitted calibration draw] |
|---|---|---|---|---|---|---|
| (a) V3 additive CQR, 25% hold-out | 0.773 [0.744, 0.799] | 9.2% | 13.5% | 86.3 | 1.00 | 207.2 [181.4, 235.4] |
| (b) pooled LogCQR, 25% hold-out | 0.772 [0.746, 0.797] | 12.1% | 10.7% | 104.3 | 1.21 | 206.7 [183.8, 231.8] |
| (c) MondrianCQR by triage, 25% hold-out | 0.775 [0.749, 0.799] | 11.8% | 10.7% | 106.1 | 1.23 | 208.0 [185.0, 233.2] |
| (d) pooled LogCQR, cross-conformal | 0.816 [0.792, 0.839] | 10.0% | 8.3% | 117.8 | 1.36 | 205.8 [184.7, 229.6] |
| (d) MondrianCQR by triage, cross-conformal | 0.815 [0.791, 0.838] | 10.1% | 8.4% | 119.4 | 1.38 | 207.6 [186.0, 231.7] |

Width ratio is the mean width of the arm divided by the mean width of (a), on the same rows. The interval score (alpha = 0.2) is a proper score: the honest reading is whether width is bought with a lower score, not whether coverage moved.

## Coverage by true-wait band (conditional on the outcome; not a guarantee)

| true wait (min) | n | (a) | (b) | (c) | (d) pooled | (d) Mondrian |
|---|---|---|---|---|---|---|
| <= 15 | 8292 | 0.817 | 0.760 | 0.765 | 0.801 | 0.800 |
| 16-60 | 5256 | 0.936 | 0.963 | 0.960 | 0.988 | 0.987 |
| 61-200 | 2312 | 0.412 | 0.546 | 0.551 | 0.647 | 0.645 |
| > 200 | 509 | 0.004 | 0.026 | 0.029 | 0.049 | 0.053 |

## Coverage by triage level

Groups with n below 100 are labelled insufficient evidence and do not enter the worst-group criterion.

| triage | n | (a) | (b) | (c) | (d) pooled | (d) Mondrian | note |
|---|---|---|---|---|---|---|---|
| 0 | 581 | 0.721 | 0.744 | 0.775 | 0.768 | 0.818 |  |
| 1 | 175 | 0.794 | 0.783 | 0.783 | 0.897 | 0.857 |  |
| 2 | 1588 | 0.787 | 0.774 | 0.755 | 0.816 | 0.809 |  |
| 3 | 5970 | 0.773 | 0.771 | 0.758 | 0.819 | 0.815 |  |
| 4 | 3509 | 0.787 | 0.795 | 0.801 | 0.840 | 0.820 |  |
| 5 | 468 | 0.780 | 0.791 | 0.818 | 0.823 | 0.810 |  |
| 7 | 613 | 0.700 | 0.747 | 0.744 | 0.767 | 0.799 |  |
| unknown | 3465 | 0.771 | 0.756 | 0.784 | 0.799 | 0.814 |  |

## Hospitals below the 0.60 coverage floor

| arm | hospitals | share below floor | min | p10 | median | p90 | max | median rows per hospital |
|---|---|---|---|---|---|---|---|---|
| (a) V3 additive CQR, 25% hold-out | 195 | 20.0% (floor 0.6) | 0.00 | 0.52 | 0.82 | 0.97 | 1.00 | 92 |
| (b) pooled LogCQR, 25% hold-out | 195 | 16.9% (floor 0.6) | 0.00 | 0.50 | 0.80 | 0.96 | 1.00 | 92 |
| (c) MondrianCQR by triage, 25% hold-out | 195 | 14.9% (floor 0.6) | 0.00 | 0.54 | 0.81 | 0.95 | 1.00 | 92 |
| (d) pooled LogCQR, cross-conformal | 195 | 11.8% (floor 0.6) | 0.00 | 0.58 | 0.86 | 0.97 | 1.00 | 92 |
| (d) MondrianCQR by triage, cross-conformal | 195 | 12.3% (floor 0.6) | 0.00 | 0.57 | 0.86 | 0.97 | 1.00 | 92 |

Per-hospital coverage is noisy at this many rows per hospital: read the spread and the share, not single hospitals.

## Calibration inputs per outer fold

| fold | 25% hold-out: calibration hospitals | hold-out log margin | cross-conformal: out-of-fold scores | cross-conformal log margin |
|---|---|---|---|---|
| 1 | 40 hospitals, 3530 rows | 0.160 | 13099 rows from 155 hospitals | 0.309 |
| 2 | 40 hospitals, 3198 rows | 0.333 | 13088 rows from 157 hospitals | 0.294 |
| 3 | 39 hospitals, 3276 rows | 0.288 | 13091 rows from 157 hospitals | 0.252 |
| 4 | 40 hospitals, 3208 rows | 0.197 | 13098 rows from 157 hospitals | 0.326 |
| 5 | 39 hospitals, 3456 rows | 0.053 | 13100 rows from 154 hospitals | 0.265 |

## S2-diag (Amendment V4-1 (v)): diagnostic only

diagnostic only (Amendment V4-1 (v)): outer folds unchanged; calibration-hospital draws of the 25% hold-out design; nothing here is an acceptance measure or is used to choose anything. Outer folds unchanged; 20 calibration-hospital draws of the 25% hold-out design (seeds 20261128 to 20261147). SD is the sample SD over draws.

| quantity | mean | SD | min | max |
|---|---|---|---|---|
| (a) additive: marginal coverage | 0.8031 | 0.0127 | 0.7727 | 0.8218 |
| (a) additive: worst triage-group coverage | 0.6950 | 0.0298 | 0.6150 | 0.7308 |
| (b) pooled: marginal coverage | 0.8025 | 0.0122 | 0.7719 | 0.8193 |
| (b) pooled: worst triage-group coverage | 0.7432 | 0.0251 | 0.6900 | 0.7814 |
| (c) Mondrian: marginal coverage | 0.7999 | 0.0106 | 0.7747 | 0.8149 |
| (c) Mondrian: worst triage-group coverage | 0.7661 | 0.0215 | 0.7129 | 0.8069 |

Per draw:

| draw | seed | (b) marginal | (c) marginal | (b) worst triage | (c) worst triage |
|---|---|---|---|---|---|
| 0 | 20261128 | 0.7719 | 0.7747 | 0.744 (triage 0) | 0.744 (triage 7) |
| 1 | 20261129 | 0.8114 | 0.8049 | 0.778 (triage 7) | 0.713 (triage 7) |
| 2 | 20261130 | 0.7969 | 0.7982 | 0.723 (triage 7) | 0.775 (triage 3) |
| 3 | 20261131 | 0.8193 | 0.8134 | 0.781 (triage 7) | 0.781 (triage 2) |
| 4 | 20261132 | 0.7937 | 0.7931 | 0.721 (triage 7) | 0.762 (triage 2) |
| 5 | 20261133 | 0.8025 | 0.7992 | 0.749 (triage 0) | 0.762 (triage 0) |
| 6 | 20261134 | 0.7831 | 0.7812 | 0.733 (triage 0) | 0.747 (triage unknown) |
| 7 | 20261135 | 0.7865 | 0.7892 | 0.723 (triage 0) | 0.747 (triage 0) |
| 8 | 20261136 | 0.8150 | 0.8107 | 0.768 (triage 7) | 0.807 (triage 3) |
| 9 | 20261137 | 0.8150 | 0.8149 | 0.741 (triage 7) | 0.768 (triage 7) |
| 10 | 20261138 | 0.8007 | 0.8013 | 0.756 (triage 0) | 0.773 (triage 7) |
| 11 | 20261139 | 0.8115 | 0.8090 | 0.698 (triage 7) | 0.777 (triage 1) |
| 12 | 20261140 | 0.8131 | 0.8145 | 0.775 (triage 7) | 0.788 (triage unknown) |
| 13 | 20261141 | 0.8040 | 0.8028 | 0.690 (triage 7) | 0.770 (triage 7) |
| 14 | 20261142 | 0.8098 | 0.8038 | 0.747 (triage 0) | 0.786 (triage 7) |
| 15 | 20261143 | 0.8050 | 0.8042 | 0.763 (triage 7) | 0.782 (triage 2) |
| 16 | 20261144 | 0.7899 | 0.7905 | 0.744 (triage 7) | 0.774 (triage unknown) |
| 17 | 20261145 | 0.8073 | 0.7977 | 0.759 (triage 7) | 0.766 (triage unknown) |
| 18 | 20261146 | 0.8087 | 0.7976 | 0.750 (triage 0) | 0.770 (triage unknown) |
| 19 | 20261147 | 0.8055 | 0.7974 | 0.721 (triage 0) | 0.730 (triage 0) |

Per outer fold: the log margin of the pooled LogCQR across the draws, and the coverage on that fold's test rows for draw 0 (the registered seed). Every draw's (log margin, coverage) pair is in the JSON under `s2_diag.per_fold_pairs`.

| fold | log margin min | mean | max | draw-0 log margin | draw-0 fold coverage (b) | draw-0 fold coverage (c) |
|---|---|---|---|---|---|---|
| 1 | 0.160 | 0.324 | 0.448 | 0.160 | 0.761 | 0.765 |
| 2 | 0.124 | 0.336 | 0.456 | 0.333 | 0.756 | 0.759 |
| 3 | 0.046 | 0.269 | 0.568 | 0.288 | 0.810 | 0.815 |
| 4 | 0.006 | 0.279 | 0.435 | 0.197 | 0.799 | 0.797 |
| 5 | 0.053 | 0.273 | 0.447 | 0.053 | 0.734 | 0.738 |

Correlation of the log margin with the fold coverage over all (draw, fold) pairs: 0.71.

### Control arm

random split of the VISITS of the calibration hospitals into two halves (seed 20261128); calibrate on one half, test on the other, both directions. The visits of a hospital are on both sides, so the data are exchangeable by construction.

| calibration | coverage on the other half |
|---|---|
| (a) V3 additive CQR (hybrid_cqr) | 0.799 |
| (b) pooled LogCQR | 0.801 |
| (c) MondrianCQR by triage | 0.803 |

Test rows: 16668. Lowest control coverage 0.799; cut-off used 0.78 (a coverage below it counts as 'below 0.80'; this cut-off is a diagnostic only and decides nothing else).

### Reading rule, applied literally

Rule fixed by the amendment: control below 0.80 means a code defect; a mean over draws near 0.80 with wide spread means the 25% design was the cause; a mean staying near 0.775 means hospitals are not exchangeable (inherent). Diagnostic cut-offs used to read the words (stated here, not part of the amendment, diagnostic only): control < 0.78; mean at or above 0.7875 counts as near 0.80, below it as near 0.775; SD at or above 0.01 counts as wide.

Outcome: **MEAN_NEAR_080_WIDE_SPREAD**: mean over draws near 0.80 with wide spread: the 25% design was the cause. (Applied to the pooled LogCQR marginal coverage: mean 0.8025, SD 0.0122; control lowest 0.799.)

## ACI replay (SECONDARY analysis, not the 7.4 measure)

SECONDARY analysis, exactly as in V1 (25% hold-out design); it is NOT the section 7.4 measure (Amendment V4-1 (ii)). Visits of each hospital in a fixed seeded order, serving window 300, alpha_t bounds [0.02, 0.5].

| calibration | replayed coverage [95% CI, hospital-cluster bootstrap, conditional on the fitted calibration draw] | bound hits | hits per 1000 visits | hospitals with a hit | mean width min |
|---|---|---|---|---|---|
| (a) V3 additive CQR (hybrid_cqr) (unbounded V3 update) | 0.806 [0.802, 0.809] | 219 | 13.4 | 12.8% | 101.1 |
| (b) pooled LogCQR | 0.804 [0.800, 0.808] | 136 | 8.3 | 17.4% | 127.8 |
| (c) MondrianCQR by triage | 0.804 [0.795, 0.812] | 168 | 10.3 | 18.5% | 123.9 |

## What this can and cannot show

- Conformal ranges give coverage of at least 80% on average under exchangeability. Hospitals are not exchangeable, and with about 39 calibration hospitals per fold the effective calibration sample is closer to the number of hospitals than to the number of visits.
- Coverage conditional on a long TRUE wait cannot be guaranteed by any distribution-free method (Barber et al.); see the true-wait table.
- The honest claim about the log-scale ranges is that they redistribute misses toward fewer long-side misses at about the same interval score, not that they are better ranges.

## Notes

- Folds: GroupKFold by hospital; the seed fixes the calibration-hospital split, the inner folds and the bootstrap.
- Hospital-cluster bootstrap intervals are CONDITIONAL ON THE FITTED CALIBRATION DRAW: they resample test hospitals only and understate the uncertainty that comes from which hospitals calibrated (Amendment V4-1 (vi)).
- Section 7.4's reference values exclude the 39 V3 final hospitals and are NOT comparable with the 195-hospital numbers here (Amendment V4-1 (vi)).
- Coverage by true-wait band is conditional on the outcome: it shows where misses sit, it is not a calibration test, and no conformal method can guarantee it (Barber et al.).
- Metrics are unweighted (individual waits); no survey weights.
