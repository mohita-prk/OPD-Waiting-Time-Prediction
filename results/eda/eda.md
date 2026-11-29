# Exploratory data analysis

Descriptive only. Nothing here was used to choose features or tune a model.

## What the data is

- Raw labelled rows: **1300** (`labelled.csv`: 1300); exact duplicates: 0; record ids unique: True.
- Rows where the typo-corrected wait differs from the original: 12.
- Missing values: none.

## Values equal to the column median, and runs of identical values

| Column | Distinct values | Median | Rows equal to median | Share | Longest identical run |
|---|---|---|---|---|---|
| patients_ahead | 113 | 46 | 20 | 1.5% | 2 |
| doctors_on_duty | 10 | 6 | 139 | 10.7% | 5 |
| arrival_hour | 11 | 13 | 124 | 9.5% | 4 |
| avg_consult_min | 161 | 12.5 | 66 | 5.1% | 2 |
| lab_tests_pending | 41 | 20 | 123 | 9.5% | 108 |
| distance_km | 383 | 20 | 6 | 0.5% | 2 |

A high share at the median is normal for whole-number columns with few levels (`doctors_on_duty`, `arrival_hour`). The anomaly is `lab_tests_pending`: a block of identical values that equals the column median is not plausible as real readings and is consistent with the earlier median imputation. It is still in the training data.

## The target: wait in minutes

| Period | n | min | p10 | p50 | p90 | max | mean | skew |
|---|---|---|---|---|---|---|---|---|
| Jan-Jun | 1000 | 14 | 44 | 72 | 102 | 141 | 72.8 | 0.131 |
| Jul-Aug | 300 | 37 | 72 | 111 | 156 | 216 | 111.23 | 0.402 |
| Month 1 | 172 | 24 | 45 | 70 | 102 | 120 | 71.38 | 0.207 |
| Month 2 | 167 | 17 | 47 | 74 | 101 | 141 | 73.5 | 0.271 |
| Month 3 | 178 | 18 | 47 | 72 | 108 | 131 | 74.53 | 0.193 |
| Month 4 | 170 | 17 | 43 | 71 | 102 | 134 | 71.69 | 0.141 |
| Month 5 | 152 | 21 | 44 | 73 | 103 | 121 | 73.32 | -0.059 |
| Month 6 | 161 | 14 | 42 | 74 | 101 | 135 | 72.35 | 0.001 |
| Month 7 | 141 | 48 | 73 | 111 | 152 | 216 | 111.04 | 0.628 |
| Month 8 | 159 | 37 | 69 | 112 | 158 | 189 | 111.39 | 0.205 |

Waits above 200 minutes: 2.

## Shift, Jan-Jun vs Jul-Aug (two-sample KS and Wasserstein distance)

| Variable | Mean Jan-Jun | Mean Jul-Aug | Max Jan-Jun | Max Jul-Aug | KS statistic | KS p-value | Wasserstein |
|---|---|---|---|---|---|---|---|
| patients_ahead | 38.564 | 75.08 | 80 | 113 | 0.5153 | 1.1e-56 | 36.516 |
| doctors_on_duty | 5.499 | 5.587 | 10 | 10 | 0.0287 | 0.99 | 0.1543 |
| arrival_hour | 12.825 | 13.07 | 18 | 18 | 0.0443 | 0.74 | 0.2597 |
| avg_consult_min | 12.241 | 12.382 | 20 | 20 | 0.04 | 0.84 | 0.2645 |
| lab_tests_pending | 19.848 | 19.807 | 40 | 40 | 0.055 | 0.47 | 1.1993 |
| distance_km | 20.414 | 20.108 | 40 | 39.9 | 0.0403 | 0.83 | 0.5569 |
| wait_min | 72.799 | 111.227 | 141 | 216 | 0.525 | 6e-59 | 38.4277 |

p-values are shown for orientation only: rows within a day are not independent, so they overstate the evidence. Use the effect sizes.

## Which columns may be used at prediction time

| Column | Meaning | Known when the patient asks? | Note |
|---|---|---|---|
| record_id | row identifier | no | Not a feature; never used by the model. |
| date | visit date | yes | Known at request time; used only for time splits and calendar features. |
| patients_ahead | people waiting ahead | yes | Read from the queue when the patient arrives. |
| doctors_on_duty | doctors on shift | yes | Known from the roster. |
| arrival_hour | hour of arrival | yes | Known. |
| avg_consult_min | typical consultation length | yes | Rolling average known before the visit. |
| lab_tests_pending | lab backlog | yes | Read from the lab system at request time. |
| distance_km | patient distance | yes | Known. |
| department | department | yes | Known. |
| wing | wing | yes | Known. |
| wait_min | the target | no | Only known after the visit; arrives later through /feedback. |
| wait_min_original | target before typo correction | no | Derived from the target; must never be a feature. |
| source | which file a row came from | no | Bookkeeping; must never be a feature. |

## Charts

![Waits by month](target_by_month.png)

![Imputation footprints](missingness.png)

![Feature shift](feature_shift.png)
