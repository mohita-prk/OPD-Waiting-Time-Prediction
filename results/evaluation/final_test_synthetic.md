# Final test (synthetic), months [11, 12]

SYNTHETIC data. SYNTHETIC data: tests the method, says nothing about a real hospital.

Deployed recipe: `refit_g0.005`. v2 FAILS against the old model on the final month.

| Model | n | MAE [95% CI] | Coverage [95% CI] | Width | Told too short |
|---|---|---|---|---|---|
| champion | 2414 | 8.59 [8.38, 8.82] | 80.2% [78.6%, 81.8%] | 26 | 3.1% |
| v2_as_shipped | 2414 | 8.92 [8.73, 9.12] | 79.7% [78.2%, 81.0%] | 27 | 3.6% |
| hgb | 2414 | 8.22 [7.99, 8.47] | - | - | 10.1% |
| rf | 2414 | 8.61 [8.34, 8.90] | - | - | 11.0% |
| ridge_scaled | 2414 | 7.42 [7.18, 7.66] | - | - | 8.7% |
| prev_month_wing_mean | 2414 | 23.13 [22.33, 23.99] | - | - | 39.7% |
| train_median | 2414 | 27.78 [27.08, 28.49] | - | - | 58.5% |

## Comparisons (A vs B: negative delta means A is better)

| Comparison | Delta MAE [95% CI] | Relative gain | Verdict |
|---|---|---|---|
| champion_vs_hgb | +0.37 [+0.20, +0.57] | -4.5% | WORSE |
| champion_vs_rf | -0.02 [-0.22, +0.20] | +0.3% | NO DETECTABLE DIFFERENCE |
| champion_vs_ridge_scaled | +1.18 [+0.96, +1.39] | -15.9% | WORSE |
| champion_vs_prev_month_wing_mean | -14.54 [-15.27, -13.84] | +62.9% | BETTER |
| champion_vs_train_median | -19.19 [-19.80, -18.57] | +69.1% | BETTER |
| v2_as_shipped_vs_hgb | +0.70 [+0.49, +0.92] | -8.6% | WORSE |

Differences smaller than about 0.19 min cannot be detected on this data. Block-length sensitivity (champion vs hgb): {"1": {"ci_low": 0.1814141214867598, "ci_high": 0.5677558541075944, "verdict": "WORSE"}, "3": {"ci_low": 0.19667344284786045, "ci_high": 0.5696745686283105, "verdict": "WORSE"}, "7": {"ci_low": 0.18556309599084989, "ci_high": 0.5830869291252919, "verdict": "WORSE"}}; robust: True.

## Success criteria (pre-registered, 2.6)

| Criterion | Result | Detail |
|---|---|---|
| a_not_worse_than_hgb | FAIL | WORSE |
| b_better_than_previous_month_wing_mean | PASS | BETTER |
| c_coverage_in_band_and_last_select_month_ok | PASS | final 0.802, last select month 0.8 |
| d_no_wing_below_floor | PASS | [] |

**All criteria pass: False**

## By wing

| wing | n | MAE | Coverage | Note |
|---|---|---|---|---|
| Annexe | 744 | 7.97 | 76.2% |  |
| New Wing | 540 | 11.56 | 83.9% |  |
| Old Wing | 1130 | 7.59 | 81.1% |  |

## By department

| department | n | MAE | Coverage | Note |
|---|---|---|---|---|
| General | 485 | 9.18 | 84.1% |  |
| Orthopaedics | 1070 | 9.15 | 83.6% |  |
| Paediatrics | 859 | 7.57 | 73.8% |  |

## Ten largest errors (champion)

| record | date | wing | department | actual | p50 | error |
|---|---|---|---|---|---|---|
| S012506 | 2025-11-07 | New Wing | Orthopaedics | 131 | 170 | +44 |
| S013266 | 2025-11-26 | New Wing | Orthopaedics | 140 | 178 | +43 |
| S014039 | 2025-12-17 | New Wing | Orthopaedics | 99 | 134 | +40 |
| S012347 | 2025-11-03 | New Wing | Orthopaedics | 122 | 158 | +40 |
| S013358 | 2025-11-29 | New Wing | General | 137 | 172 | +39 |
| S012790 | 2025-11-14 | New Wing | Orthopaedics | 144 | 176 | +37 |
| S012418 | 2025-11-04 | New Wing | General | 155 | 187 | +37 |
| S013073 | 2025-11-21 | New Wing | General | 125 | 156 | +35 |
| S013230 | 2025-11-25 | New Wing | Orthopaedics | 153 | 183 | +35 |
| S014436 | 2025-12-26 | New Wing | Orthopaedics | 130 | 160 | +35 |
