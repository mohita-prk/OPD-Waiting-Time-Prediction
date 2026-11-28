# NHAMCS native-schema evaluation, FINAL test (read once)

**REAL DATA: US emergency departments, CDC NHAMCS 2019 (not an Indian outpatient clinic, not any specific hospital).** Unweighted metrics (individual waits); national estimates would need the survey weights. Protocol: `docs/NHAMCS_NATIVE_PROTOCOL.md`.

Protocol SHA-256: `f2ca570eea3eb023386295ef826f1d5ac481c75669bff1fc873e5b4b08863d72`

Split by hospital: 156 development hospitals (13406 visits), 39 final hospitals (2963 visits), overlap 0.

Frozen choice from development: **ridge_log**. Re-run reason: none (first run).

## Scores

| model | MAE min [95% CI] | pinball 0.1 / 0.5 / 0.9 | under-estimate by 15+ min | 80% range coverage [95% CI] | mean width min |
|---|---|---|---|---|---|
| global_median | 33.60 [23.30, 47.70] | 3.87 / 16.80 / 17.30 | 30.1% | 0.777 [0.697, 0.847] | 94.0 |
| global_mean | 41.48 [33.74, 52.62] | n/a | 18.7% | n/a | n/a |
| median_by_triage | 33.49 [23.24, 47.59] | 3.91 / 16.74 / 18.05 | 29.6% | 0.758 [0.672, 0.836] | 94.5 |
| ridge_log | 33.09 [23.32, 46.50] | n/a | 29.3% | n/a | n/a |
| hgb_point | 33.63 [24.11, 46.77] | n/a | 29.7% | n/a | n/a |
| hgb_quantile | 33.61 [24.09, 46.75] | 4.03 / 16.81 / 16.54 | 29.7% | 0.688 [0.606, 0.767] | 80.1 |
| hybrid_cqr | 33.74 [24.20, 47.04] | 4.19 / 16.87 / 16.54 | 28.5% | 0.767 [0.684, 0.840] | 79.7 |
| hybrid_raw | 33.74 [24.20, 47.04] | 4.19 / 16.87 / 16.54 | 28.5% | 0.674 [0.590, 0.752] | 75.1 |

Pinball loss for `hybrid_cqr` uses the raw quantile heads; its range is the conformal one.

## Comparisons

A versus `median_by_triage` (identical rows; negative difference = A better; hospital-block bootstrap):

| A | MAE A | MAE baseline | mean difference min [95% CI] | relative gain | verdict | smaller than X min cannot be detected |
|---|---|---|---|---|---|---|
| global_median | 33.60 | 33.49 | 0.11 [-0.24, 0.61] | -0.3% | **NO DETECTABLE DIFFERENCE** | 0.42 |
| global_mean | 41.48 | 33.49 | 7.99 [3.85, 11.77] | -23.9% | **WORSE** | 3.96 |
| ridge_log | 33.09 | 33.49 | -0.40 [-1.51, 0.64] | 1.2% | **NO DETECTABLE DIFFERENCE** | 1.07 |
| hgb_point | 33.63 | 33.49 | 0.14 [-1.46, 1.69] | -0.4% | **NO DETECTABLE DIFFERENCE** | 1.58 |
| hgb_quantile | 33.61 | 33.49 | 0.13 [-1.47, 1.68] | -0.4% | **NO DETECTABLE DIFFERENCE** | 1.58 |
| hybrid_cqr | 33.74 | 33.49 | 0.26 [-1.21, 1.65] | -0.8% | **NO DETECTABLE DIFFERENCE** | 1.43 |
| hybrid_raw | 33.74 | 33.49 | 0.26 [-1.21, 1.65] | -0.8% | **NO DETECTABLE DIFFERENCE** | 1.43 |

A versus `global_median` (identical rows; negative difference = A better; hospital-block bootstrap):

| A | MAE A | MAE baseline | mean difference min [95% CI] | relative gain | verdict | smaller than X min cannot be detected |
|---|---|---|---|---|---|---|
| global_mean | 41.48 | 33.60 | 7.88 [3.70, 11.72] | -23.4% | **WORSE** | 4.01 |
| median_by_triage | 33.49 | 33.60 | -0.11 [-0.61, 0.24] | 0.3% | **NO DETECTABLE DIFFERENCE** | 0.42 |
| ridge_log | 33.09 | 33.60 | -0.51 [-1.63, 0.54] | 1.5% | **NO DETECTABLE DIFFERENCE** | 1.08 |
| hgb_point | 33.63 | 33.60 | 0.02 [-1.67, 1.64] | -0.1% | **NO DETECTABLE DIFFERENCE** | 1.66 |
| hgb_quantile | 33.61 | 33.60 | 0.01 [-1.68, 1.63] | -0.0% | **NO DETECTABLE DIFFERENCE** | 1.66 |
| hybrid_cqr | 33.74 | 33.60 | 0.14 [-1.48, 1.67] | -0.4% | **NO DETECTABLE DIFFERENCE** | 1.58 |
| hybrid_raw | 33.74 | 33.60 | 0.14 [-1.48, 1.67] | -0.4% | **NO DETECTABLE DIFFERENCE** | 1.58 |

## Pre-registered success criteria

- S1 range calibration (hybrid_cqr): coverage 0.767 (95% CI 0.684 to 0.840) against the band [0.7, 0.9]: **PASS**.
- S2 selected candidate `ridge_log` versus median by triage: **NO DETECTABLE DIFFERENCE** (difference -0.40 min, CI -1.51 to 0.64, relative gain 1.2%).

## Calibration diagnostics

coverage by true-wait band is conditional on the outcome: it shows where misses sit, it is not a calibration test

#### Range of `hybrid_cqr`

Across 39 hospitals the per-hospital coverage has min 0.15, p10 0.38, median 0.83, p90 0.98, max 1.00; 20.5% of hospitals are below 0.60 (median 84 rows per hospital; per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals).

By triage level:

| triage level | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 0 | 74 | 0.865 | 9.5% | 4.1% | 91.7 |  |
| 1 | 68 | 0.662 | 1.5% | 32.4% | 59.1 |  |
| 2 | 245 | 0.837 | 4.9% | 11.4% | 65.8 |  |
| 3 | 887 | 0.750 | 10.6% | 14.4% | 78.0 |  |
| 4 | 602 | 0.766 | 12.5% | 11.0% | 71.0 |  |
| 5 | 81 | 0.889 | 0.0% | 11.1% | 79.9 |  |
| 7 | 191 | 0.356 | 27.2% | 37.2% | 68.7 |  |
| unknown | 815 | 0.850 | 8.2% | 6.7% | 95.4 |  |

By region:

| region | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 1 | 531 | 0.727 | 6.2% | 21.1% | 97.5 |  |
| 2 | 691 | 0.818 | 4.3% | 13.9% | 55.3 |  |
| 3 | 1185 | 0.742 | 16.0% | 9.8% | 81.4 |  |
| 4 | 556 | 0.797 | 9.9% | 10.4% | 89.6 |  |

By true wait band (min):

| true wait band (min) | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| <= 15 | 1570 | 0.803 | 19.6% | 0.1% | 74.9 |  |
| 16-60 | 897 | 0.968 | 0.0% | 3.2% | 81.6 |  |
| 61-200 | 394 | 0.365 | 0.0% | 63.5% | 88.8 |  |
| > 200 | 102 | 0.000 | 0.0% | 100.0% | 102.4 |  |

#### Range of `hybrid_raw`

Across 39 hospitals the per-hospital coverage has min 0.06, p10 0.31, median 0.70, p90 0.93, max 1.00; 30.8% of hospitals are below 0.60 (median 84 rows per hospital; per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals).

By triage level:

| triage level | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 0 | 74 | 0.784 | 17.6% | 4.1% | 86.9 |  |
| 1 | 68 | 0.632 | 2.9% | 33.8% | 56.0 |  |
| 2 | 245 | 0.743 | 13.9% | 11.8% | 61.8 |  |
| 3 | 887 | 0.652 | 20.1% | 14.8% | 73.5 |  |
| 4 | 602 | 0.658 | 22.6% | 11.6% | 66.4 |  |
| 5 | 81 | 0.815 | 7.4% | 11.1% | 75.5 |  |
| 7 | 191 | 0.309 | 31.4% | 37.7% | 63.7 |  |
| unknown | 815 | 0.753 | 17.8% | 6.9% | 90.6 |  |

By region:

| region | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 1 | 531 | 0.653 | 13.2% | 21.5% | 92.7 |  |
| 2 | 691 | 0.724 | 12.7% | 14.9% | 51.2 |  |
| 3 | 1185 | 0.679 | 22.1% | 10.0% | 76.7 |  |
| 4 | 556 | 0.619 | 27.7% | 10.4% | 84.9 |  |

By true wait band (min):

| true wait band (min) | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| <= 15 | 1570 | 0.633 | 36.6% | 0.1% | 70.4 |  |
| 16-60 | 897 | 0.959 | 0.0% | 4.1% | 76.9 |  |
| 61-200 | 394 | 0.360 | 0.0% | 64.0% | 84.1 |  |
| > 200 | 102 | 0.000 | 0.0% | 100.0% | 98.0 |  |

#### Range of `hgb_quantile`

Across 39 hospitals the per-hospital coverage has min 0.09, p10 0.32, median 0.73, p90 0.94, max 1.00; 28.2% of hospitals are below 0.60 (median 84 rows per hospital; per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals).

By triage level:

| triage level | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 0 | 74 | 0.838 | 14.9% | 1.4% | 141.9 |  |
| 1 | 68 | 0.676 | 2.9% | 29.4% | 68.7 |  |
| 2 | 245 | 0.714 | 16.3% | 12.2% | 69.6 |  |
| 3 | 887 | 0.660 | 19.3% | 14.8% | 79.9 |  |
| 4 | 602 | 0.689 | 20.3% | 10.8% | 72.6 |  |
| 5 | 81 | 0.790 | 9.9% | 11.1% | 87.9 |  |
| 7 | 191 | 0.309 | 29.3% | 39.8% | 62.3 |  |
| unknown | 815 | 0.778 | 14.4% | 7.9% | 87.5 |  |

By region:

| region | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 1 | 531 | 0.712 | 11.1% | 17.7% | 125.6 |  |
| 2 | 691 | 0.695 | 14.0% | 16.5% | 50.4 |  |
| 3 | 1185 | 0.695 | 19.7% | 10.8% | 75.4 |  |
| 4 | 556 | 0.644 | 24.8% | 10.8% | 83.4 |  |

By true wait band (min):

| true wait band (min) | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| <= 15 | 1570 | 0.661 | 33.6% | 0.3% | 75.7 |  |
| 16-60 | 897 | 0.949 | 0.0% | 5.1% | 80.5 |  |
| 61-200 | 394 | 0.383 | 0.0% | 61.7% | 90.1 |  |
| > 200 | 102 | 0.000 | 0.0% | 100.0% | 105.0 |  |

#### Range of `median_by_triage`

Across 39 hospitals the per-hospital coverage has min 0.12, p10 0.45, median 0.83, p90 0.98, max 1.00; 25.6% of hospitals are below 0.60 (median 84 rows per hospital; per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals).

By triage level:

| triage level | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 0 | 74 | 0.946 | 2.7% | 2.7% | 110.0 |  |
| 1 | 68 | 0.588 | 0.0% | 41.2% | 32.0 |  |
| 2 | 245 | 0.792 | 13.1% | 7.8% | 89.0 |  |
| 3 | 887 | 0.759 | 12.6% | 11.5% | 97.8 |  |
| 4 | 602 | 0.743 | 16.9% | 8.8% | 84.0 |  |
| 5 | 81 | 0.877 | 3.7% | 8.6% | 83.4 |  |
| 7 | 191 | 0.377 | 26.7% | 35.6% | 70.0 |  |
| unknown | 815 | 0.834 | 11.2% | 5.4% | 111.0 |  |

By region:

| region | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 1 | 531 | 0.742 | 2.4% | 23.4% | 93.8 |  |
| 2 | 691 | 0.809 | 10.9% | 8.2% | 88.5 |  |
| 3 | 1185 | 0.751 | 16.6% | 8.3% | 94.2 |  |
| 4 | 556 | 0.727 | 19.4% | 7.9% | 103.3 |  |

By true wait band (min):

| true wait band (min) | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| <= 15 | 1570 | 0.750 | 25.0% | 0.0% | 95.0 |  |
| 16-60 | 897 | 0.992 | 0.0% | 0.8% | 96.1 |  |
| 61-200 | 394 | 0.457 | 0.0% | 54.3% | 90.7 |  |
| > 200 | 102 | 0.000 | 0.0% | 100.0% | 88.0 |  |

