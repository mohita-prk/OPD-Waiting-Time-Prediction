# NHAMCS native-schema evaluation (REAL DATA)

**REAL DATA: US emergency departments, CDC NHAMCS 2019 (not an Indian outpatient clinic, not any specific hospital).** Nothing here describes an Indian outpatient clinic or any specific hospital. All numbers below are copied by code from `dev_cv.json` and `final_test.json` in this folder. Metrics are unweighted; national estimates would need the survey weights.

## What was done

- The protocol `docs/NHAMCS_NATIVE_PROTOCOL.md` was written and hashed before any model was fitted (SHA-256 `f2ca570eea3eb023386295ef826f1d5ac481c75669bff1fc873e5b4b08863d72`, registered 2026-11-27T23:07:51+00:00).
- Split by hospital, stratified by region, seed 20261128: 156 development hospitals (13406 visits) and 39 final hospitals (2963 visits); hospitals present in both parts: 0.
- Development: 5-fold GroupKFold by hospital; selection rule applied to development results only: **ridge_log** was selected.
- The final hospitals were read once by the frozen code.

## The typo rule does not apply

509 of 16369 real waits exceed 200 min and 52 exceed 600 min (longest 1440 min). The clinic project's rule would have divided 509 real long waits by 10. It was not applied.

## Development results (out-of-fold, development hospitals only)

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

A versus `median_by_triage` (identical rows; negative difference = A better; hospital-block bootstrap):

| A | MAE A | MAE baseline | mean difference min [95% CI] | relative gain | verdict | smaller than X min cannot be detected |
|---|---|---|---|---|---|---|
| ridge_log | 33.01 | 33.04 | -0.03 [-0.54, 0.51] | 0.1% | **NO DETECTABLE DIFFERENCE** | 0.52 |
| hgb_point | 33.52 | 33.04 | 0.49 [-0.30, 1.40] | -1.5% | **NO DETECTABLE DIFFERENCE** | 0.85 |
| hgb_quantile | 33.52 | 33.04 | 0.48 [-0.30, 1.39] | -1.5% | **NO DETECTABLE DIFFERENCE** | 0.85 |
| hybrid_cqr | 34.03 | 33.04 | 0.99 [0.18, 1.87] | -3.0% | **WORSE** | 0.84 |

## Final results (held-out hospitals, read once)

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

## Answers to the pre-registered questions

- Does the 80% range stay calibrated on real skewed waits? Final coverage of `hybrid_cqr` is 0.767 (95% CI 0.684 to 0.840) against the band [0.7, 0.9]: **PASS**. The nominal level is 0.80.
- Does the selected candidate (`ridge_log`) beat median-by-triage? **NO DETECTABLE DIFFERENCE** (MAE difference -0.40 min, CI -1.51 to 0.64, relative gain 1.2%).
- Descriptive verdicts of every candidate against median-by-triage on the final hospitals: ridge_log: NO DETECTABLE DIFFERENCE; hgb_point: NO DETECTABLE DIFFERENCE; hgb_quantile: NO DETECTABLE DIFFERENCE; hybrid_cqr: NO DETECTABLE DIFFERENCE.

## Where the range fails or holds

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

## Limits

- NHAMCS is a sample of US hospitals, each seen for one 4-week window; this tests the method on real, skewed data, not any hospital's queue.
- The survey has no queue length or staffing columns, so the clinic model's key inputs do not exist here; the native hybrid drops the constraints that need them.
- Intervals are hospital-block bootstrap intervals with few hospitals; see the CI half-widths in the comparison tables.
- `dev_cv.md` and `final_test.md` hold the full tables, `ledger.json` the run log, `protocol_hash.json` the registered hash.

