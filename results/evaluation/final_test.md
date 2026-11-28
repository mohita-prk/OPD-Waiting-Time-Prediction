# Final test (real), months [8]

August was already seen by earlier decisions (previously-seen, single-use final month), not an independent test.

Deployed recipe: `v2_g0.05`. v2 FAILS against the old model on the final month.

| Model | n | MAE [95% CI] | Coverage [95% CI] | Width | Told too short |
|---|---|---|---|---|---|
| champion | 159 | 7.67 [6.93, 8.42] | 79.9% [74.5%, 86.0%] | 26 | 4.4% |
| v2_as_shipped | 159 | 8.18 [7.54, 8.88] | 94.3% [90.5%, 98.1%] | 38 | 3.1% |
| hgb | 159 | 7.03 [6.19, 7.82] | - | - | 8.8% |
| rf | 159 | 8.34 [7.06, 9.46] | - | - | 11.9% |
| ridge_scaled | 159 | 8.93 [7.30, 10.52] | - | - | 15.1% |
| prev_month_wing_mean | 159 | 25.45 [23.41, 27.38] | - | - | 40.9% |
| train_median | 159 | 39.76 [35.34, 43.10] | - | - | 73.0% |

## Comparisons (A vs B: negative delta means A is better)

| Comparison | Delta MAE [95% CI] | Relative gain | Verdict |
|---|---|---|---|
| champion_vs_hgb | +0.64 [-0.49, +1.75] | -9.1% | NO DETECTABLE DIFFERENCE |
| champion_vs_rf | -0.66 [-1.81, +0.57] | +8.0% | NO DETECTABLE DIFFERENCE |
| champion_vs_ridge_scaled | -1.26 [-2.80, +0.29] | +14.1% | NO DETECTABLE DIFFERENCE |
| champion_vs_prev_month_wing_mean | -17.77 [-19.43, -16.05] | +69.8% | BETTER |
| champion_vs_train_median | -32.09 [-35.28, -27.92] | +80.7% | BETTER |
| v2_as_shipped_vs_hgb | +1.15 [+0.10, +2.26] | -16.3% | WORSE |

Differences smaller than about 1.12 min cannot be detected on this data. Block-length sensitivity (champion vs hgb): {"1": {"ci_low": -0.7737036307609249, "ci_high": 2.002795572838975, "verdict": "NO DETECTABLE DIFFERENCE"}, "3": {"ci_low": -0.4901625676352026, "ci_high": 1.749970864498332, "verdict": "NO DETECTABLE DIFFERENCE"}, "7": {"ci_low": -0.2902635575692212, "ci_high": 1.4392321801141916, "verdict": "NO DETECTABLE DIFFERENCE"}}; robust: True.

## Success criteria (pre-registered, 2.6)

| Criterion | Result | Detail |
|---|---|---|
| a_not_worse_than_hgb | PASS | NO DETECTABLE DIFFERENCE |
| b_better_than_previous_month_wing_mean | PASS | BETTER |
| c_coverage_in_band_and_last_select_month_ok | PASS | final 0.799, last select month 0.7801418439716312 |
| d_no_wing_below_floor | PASS | [] |

**All criteria pass: True**

## By wing

| wing | n | MAE | Coverage | Note |
|---|---|---|---|---|
| Annexe | 45 | 6.67 | 84.4% |  |
| New Wing | 28 | 12.14 | 57.1% | insufficient evidence (n < 30) |
| Old Wing | 86 | 6.75 | 84.9% |  |

## By department

| department | n | MAE | Coverage | Note |
|---|---|---|---|---|
| General | 26 | 7.82 | 76.9% | insufficient evidence (n < 30) |
| Orthopaedics | 75 | 7.66 | 77.3% |  |
| Paediatrics | 58 | 7.62 | 84.5% |  |

## Ten largest errors (champion)

| record | date | wing | department | actual | p50 | error |
|---|---|---|---|---|---|---|
| R20243 | 2026-08-23 | New Wing | Paediatrics | 68 | 93 | +28 |
| R20227 | 2026-08-20 | New Wing | Paediatrics | 67 | 91 | +27 |
| R20238 | 2026-08-22 | New Wing | Paediatrics | 189 | 162 | -23 |
| R20144 | 2026-08-01 | New Wing | Orthopaedics | 121 | 93 | -21 |
| R20233 | 2026-08-21 | New Wing | General | 99 | 114 | +18 |
| R20146 | 2026-08-01 | New Wing | Paediatrics | 107 | 82 | -18 |
| R20275 | 2026-08-28 | New Wing | General | 94 | 109 | +18 |
| R20167 | 2026-08-08 | New Wing | Paediatrics | 186 | 166 | -18 |
| R20182 | 2026-08-10 | Annexe | Orthopaedics | 160 | 140 | -17 |
| R20252 | 2026-08-24 | Old Wing | Orthopaedics | 187 | 166 | -17 |
