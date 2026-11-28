# NHAMCS native-schema evaluation, development (grouped CV)

**REAL DATA: US emergency departments, CDC NHAMCS 2019 (not an Indian outpatient clinic, not any specific hospital).** Unweighted metrics (individual waits); national estimates would need the survey weights. Protocol: `docs/NHAMCS_NATIVE_PROTOCOL.md`.

Protocol SHA-256: `f2ca570eea3eb023386295ef826f1d5ac481c75669bff1fc873e5b4b08863d72`

Split by hospital: 156 development hospitals (13406 visits), 39 final hospitals (2963 visits), overlap 0.

Selected on development only: **ridge_log** (lowest pooled out-of-fold development MAE among the candidates; ties within 0.1 min go to the earlier of ['ridge_log', 'hgb_point', 'hgb_quantile', 'hybrid_cqr']).

## Scores

| model | MAE min [95% CI] | pinball 0.1 / 0.5 / 0.9 | under-estimate by 15+ min | 80% range coverage [95% CI] | mean width min |
|---|---|---|---|---|---|
| global_median | 33.02 [28.70, 37.64] | 3.84 / 16.51 / 16.48 | 31.7% | 0.826 [0.802, 0.849] | 94.0 |
| global_mean | 39.96 [36.98, 43.16] | n/a | 19.6% | n/a | n/a |
| median_by_triage | 33.04 [28.74, 37.70] | 3.84 / 16.52 / 16.61 | 31.6% | 0.814 [0.790, 0.837] | 96.5 |
| ridge_log | 33.01 [28.85, 37.46] | n/a | 31.4% | n/a | n/a |
| hgb_point | 33.52 [29.37, 38.04] | n/a | 30.6% | n/a | n/a |
| hgb_quantile | 33.52 [29.36, 38.03] | 3.96 / 16.76 / 16.98 | 30.6% | 0.715 [0.683, 0.746] | 84.3 |
| hybrid_cqr | 34.03 [29.85, 38.55] | 4.09 / 17.01 / 17.44 | 30.4% | 0.810 [0.780, 0.838] | 87.2 |
| hybrid_raw | 34.03 [29.85, 38.55] | 4.09 / 17.01 / 17.44 | 30.4% | 0.686 [0.656, 0.716] | 80.9 |

Pinball loss for `hybrid_cqr` uses the raw quantile heads; its range is the conformal one.

## Comparisons

A versus `median_by_triage` (identical rows; negative difference = A better; hospital-block bootstrap):

| A | MAE A | MAE baseline | mean difference min [95% CI] | relative gain | verdict | smaller than X min cannot be detected |
|---|---|---|---|---|---|---|
| global_median | 33.02 | 33.04 | -0.02 [-0.18, 0.12] | 0.1% | **NO DETECTABLE DIFFERENCE** | 0.15 |
| global_mean | 39.96 | 33.04 | 6.92 [4.92, 8.90] | -20.9% | **WORSE** | 1.99 |
| ridge_log | 33.01 | 33.04 | -0.03 [-0.54, 0.51] | 0.1% | **NO DETECTABLE DIFFERENCE** | 0.52 |
| hgb_point | 33.52 | 33.04 | 0.49 [-0.30, 1.40] | -1.5% | **NO DETECTABLE DIFFERENCE** | 0.85 |
| hgb_quantile | 33.52 | 33.04 | 0.48 [-0.30, 1.39] | -1.5% | **NO DETECTABLE DIFFERENCE** | 0.85 |
| hybrid_cqr | 34.03 | 33.04 | 0.99 [0.18, 1.87] | -3.0% | **WORSE** | 0.84 |
| hybrid_raw | 34.03 | 33.04 | 0.99 [0.18, 1.87] | -3.0% | **WORSE** | 0.84 |

A versus `global_median` (identical rows; negative difference = A better; hospital-block bootstrap):

| A | MAE A | MAE baseline | mean difference min [95% CI] | relative gain | verdict | smaller than X min cannot be detected |
|---|---|---|---|---|---|---|
| global_mean | 39.96 | 33.02 | 6.94 [4.94, 8.91] | -21.0% | **WORSE** | 1.99 |
| median_by_triage | 33.04 | 33.02 | 0.02 [-0.12, 0.18] | -0.1% | **NO DETECTABLE DIFFERENCE** | 0.15 |
| ridge_log | 33.01 | 33.02 | -0.01 [-0.55, 0.56] | 0.0% | **NO DETECTABLE DIFFERENCE** | 0.55 |
| hgb_point | 33.52 | 33.02 | 0.51 [-0.32, 1.44] | -1.5% | **NO DETECTABLE DIFFERENCE** | 0.88 |
| hgb_quantile | 33.52 | 33.02 | 0.50 [-0.32, 1.43] | -1.5% | **NO DETECTABLE DIFFERENCE** | 0.88 |
| hybrid_cqr | 34.03 | 33.02 | 1.01 [0.16, 1.95] | -3.1% | **WORSE** | 0.90 |
| hybrid_raw | 34.03 | 33.02 | 1.01 [0.16, 1.95] | -3.1% | **WORSE** | 0.90 |

## Calibration diagnostics

coverage by true-wait band is conditional on the outcome: it shows where misses sit, it is not a calibration test

#### Range of `hybrid_cqr`

Across 156 hospitals the per-hospital coverage has min 0.24, p10 0.55, median 0.86, p90 0.99, max 1.00; 12.2% of hospitals are below 0.60 (median 93 rows per hospital; per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals).

By triage level:

| triage level | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 0 | 507 | 0.653 | 20.5% | 14.2% | 101.9 |  |
| 1 | 107 | 0.935 | 0.0% | 6.5% | 59.9 |  |
| 2 | 1343 | 0.824 | 3.4% | 14.3% | 79.4 |  |
| 3 | 5083 | 0.817 | 4.8% | 13.5% | 89.9 |  |
| 4 | 2907 | 0.820 | 5.0% | 13.1% | 81.7 |  |
| 5 | 387 | 0.801 | 4.9% | 15.0% | 74.3 |  |
| 7 | 422 | 0.813 | 8.1% | 10.7% | 93.6 |  |
| unknown | 2650 | 0.803 | 5.9% | 13.7% | 91.2 |  |

By region:

| region | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 1 | 2810 | 0.744 | 9.9% | 15.7% | 112.3 |  |
| 2 | 3130 | 0.816 | 5.6% | 12.8% | 76.3 |  |
| 3 | 4836 | 0.836 | 3.3% | 13.2% | 81.4 |  |
| 4 | 2630 | 0.824 | 5.2% | 12.4% | 84.1 |  |

By true wait band (min):

| true wait band (min) | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| <= 15 | 6722 | 0.891 | 10.8% | 0.1% | 85.0 |  |
| 16-60 | 4359 | 0.952 | 0.4% | 4.3% | 89.1 |  |
| 61-200 | 1918 | 0.371 | 0.0% | 62.9% | 89.5 |  |
| > 200 | 407 | 0.005 | 0.0% | 99.5% | 93.3 |  |

#### Range of `hybrid_raw`

Across 156 hospitals the per-hospital coverage has min 0.00, p10 0.45, median 0.72, p90 0.89, max 1.00; 29.5% of hospitals are below 0.60 (median 93 rows per hospital; per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals).

By triage level:

| triage level | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 0 | 507 | 0.574 | 27.4% | 15.2% | 95.9 |  |
| 1 | 107 | 0.822 | 11.2% | 6.5% | 56.3 |  |
| 2 | 1343 | 0.704 | 14.4% | 15.2% | 73.7 |  |
| 3 | 5083 | 0.693 | 16.4% | 14.3% | 83.7 |  |
| 4 | 2907 | 0.693 | 16.5% | 14.2% | 75.1 |  |
| 5 | 387 | 0.654 | 19.1% | 15.5% | 68.1 |  |
| 7 | 422 | 0.709 | 17.1% | 12.1% | 86.1 |  |
| unknown | 2650 | 0.674 | 18.0% | 14.6% | 84.7 |  |

By region:

| region | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 1 | 2810 | 0.658 | 18.0% | 16.3% | 105.3 |  |
| 2 | 3130 | 0.665 | 19.2% | 14.3% | 70.2 |  |
| 3 | 4836 | 0.712 | 14.8% | 14.0% | 75.4 |  |
| 4 | 2630 | 0.692 | 17.6% | 13.2% | 77.6 |  |

By true wait band (min):

| true wait band (min) | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| <= 15 | 6722 | 0.663 | 33.5% | 0.1% | 78.8 |  |
| 16-60 | 4359 | 0.936 | 0.7% | 5.7% | 82.6 |  |
| 61-200 | 1918 | 0.340 | 0.0% | 66.0% | 83.1 |  |
| > 200 | 407 | 0.005 | 0.0% | 99.5% | 86.9 |  |

#### Range of `hgb_quantile`

Across 156 hospitals the per-hospital coverage has min 0.00, p10 0.46, median 0.75, p90 0.91, max 1.00; 26.3% of hospitals are below 0.60 (median 93 rows per hospital; per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals).

By triage level:

| triage level | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 0 | 507 | 0.679 | 21.5% | 10.7% | 115.6 |  |
| 1 | 107 | 0.701 | 20.6% | 9.3% | 52.9 |  |
| 2 | 1343 | 0.707 | 15.6% | 13.7% | 76.2 |  |
| 3 | 5083 | 0.727 | 14.6% | 12.7% | 88.2 |  |
| 4 | 2907 | 0.741 | 12.0% | 13.9% | 76.0 |  |
| 5 | 387 | 0.718 | 13.7% | 14.5% | 71.8 |  |
| 7 | 422 | 0.777 | 7.1% | 15.2% | 73.6 |  |
| unknown | 2650 | 0.664 | 18.3% | 15.3% | 88.8 |  |

By region:

| region | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 1 | 2810 | 0.687 | 16.1% | 15.2% | 115.2 |  |
| 2 | 3130 | 0.697 | 17.3% | 13.0% | 72.3 |  |
| 3 | 4836 | 0.742 | 13.1% | 12.7% | 79.0 |  |
| 4 | 2630 | 0.716 | 14.2% | 14.2% | 75.3 |  |

By true wait band (min):

| true wait band (min) | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| <= 15 | 6722 | 0.704 | 29.5% | 0.1% | 83.0 |  |
| 16-60 | 4359 | 0.944 | 0.3% | 5.3% | 83.8 |  |
| 61-200 | 1918 | 0.385 | 0.0% | 61.5% | 87.9 |  |
| > 200 | 407 | 0.002 | 0.0% | 99.8% | 93.6 |  |

#### Range of `median_by_triage`

Across 156 hospitals the per-hospital coverage has min 0.00, p10 0.60, median 0.85, p90 0.96, max 1.00; 10.3% of hospitals are below 0.60 (median 93 rows per hospital; per-hospital coverage is noisy at this many rows per hospital; read the spread, not single hospitals).

By triage level:

| triage level | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 0 | 507 | 0.785 | 9.9% | 11.6% | 133.6 |  |
| 1 | 107 | 0.879 | 0.0% | 12.1% | 31.2 |  |
| 2 | 1343 | 0.804 | 9.2% | 10.3% | 88.5 |  |
| 3 | 5083 | 0.822 | 7.6% | 10.2% | 98.3 |  |
| 4 | 2907 | 0.810 | 8.7% | 10.3% | 85.0 |  |
| 5 | 387 | 0.819 | 8.0% | 10.1% | 84.2 |  |
| 7 | 422 | 0.827 | 8.8% | 8.5% | 76.4 |  |
| unknown | 2650 | 0.809 | 9.1% | 10.0% | 110.2 |  |

By region:

| region | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| 1 | 2810 | 0.799 | 3.6% | 16.5% | 95.5 |  |
| 2 | 3130 | 0.809 | 12.0% | 7.2% | 101.3 |  |
| 3 | 4836 | 0.821 | 8.5% | 9.4% | 94.5 |  |
| 4 | 2630 | 0.824 | 9.0% | 8.6% | 95.5 |  |

By true wait band (min):

| true wait band (min) | n | coverage | missed below | missed above | mean width min | note |
|---|---|---|---|---|---|---|
| <= 15 | 6722 | 0.833 | 16.7% | 0.0% | 97.3 |  |
| 16-60 | 4359 | 0.998 | 0.0% | 0.2% | 96.2 |  |
| 61-200 | 1918 | 0.503 | 0.0% | 49.7% | 94.4 |  |
| > 200 | 407 | 0.000 | 0.0% | 100.0% | 95.6 |  |

## Test of an assumption: the clinic project's typo rule

Of 16369 valid waits, 509 exceed 200 min (3.1%) and 52 exceed 600 min (0.3%); the longest is 1440 min. The rule (divide waits above 200 by 10) would alter 509 visits, 27.8% of all waiting minutes. **NOT applied: waits above the threshold are real long waits in this survey.**

