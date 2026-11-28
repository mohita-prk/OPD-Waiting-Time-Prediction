# V4 calibration check (S2): additive vs log-scale vs Mondrian ranges

**REAL DATA: US emergency departments, CDC NHAMCS 2019, development data (not an Indian outpatient clinic, not any specific hospital)**

Development data only: NHAMCS 2019, 16369 visits with a recorded wait, 195 hospitals. The sealed final-test years (2020-2022) and `synth_v2` are not used here. Nothing in this file describes an Indian outpatient clinic. Generated from `calibration_check.json` only; nothing was tuned (all values come from `config/v4/*.yaml`).

Method: 5-fold grouped cross-validation by hospital; in each training set 25% of the hospitals (stratified by region) are held back to calibrate; the same raw quantiles (ridge on log(y + 1) plus boosted quantile heads) are then calibrated three ways and scored on the pooled out-of-fold predictions. Confidence intervals: hospital-cluster bootstrap (10000 resamples, seed 20261128).

## What this can and cannot show

- Conformal ranges give coverage of at least 80% on average, and the same inside each pre-defined group (here triage level) that has enough calibration data, if the data are exchangeable. They are not a guarantee for any single patient.
- Coverage conditional on a long TRUE wait cannot be guaranteed by any distribution-free method (Barber et al.), and the tables below show it: see the true-wait band table.
- Hospital-level coverage (below) depends on how different hospitals are, which the triage groups do not capture.

## Acceptance criteria of protocol 7.4 for (c) MondrianCQR by triage

| criterion | value | threshold | met |
|---|---|---|---|
| worst triage-group coverage (groups with n >= 100) | 0.744 (triage 7, n = 613) | >= 0.75 | NO |
| marginal 80% coverage | 0.775 | in [0.78, 0.85] | NO |
| share of hospitals with coverage below 0.6 (reported only) | 14.9% | <= 10.0% | NO (reported only) |
| mean width ratio vs (a) (reported, no threshold) | 1.23 | none | n/a |

Stage verdict on the two criteria this stage owns (worst triage group and marginal coverage): **NOT MET**. The first two criteria are the ones this stage is accepted on; the hospital criterion is reported only: it is expected to depend mainly on the S4 unit offsets, not on this stage.

## Marginal coverage, width and interval score

| calibration | coverage [95% CI] | in [0.78, 0.85] | missed below | missed above | mean width min | median width min | mean width ratio vs (a) | median width ratio vs (a) | interval score (lower is better) [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| raw quantiles (no calibration, reference) | 0.711 [0.682, 0.738] | no | 15.0% | 14.0% | 83.4 | 76.5 | 0.97 | 0.96 | 208.4 [182.3, 236.8] |
| (a) V3 additive CQR (hybrid_cqr) | 0.773 [0.744, 0.799] | no | 9.2% | 13.5% | 86.3 | 79.7 | 1.00 | 1.00 | 207.2 [181.4, 235.4] |
| (b) pooled LogCQR | 0.772 [0.746, 0.797] | no | 12.1% | 10.7% | 104.3 | 95.1 | 1.21 | 1.19 | 206.7 [183.8, 231.8] |
| (c) MondrianCQR by triage | 0.775 [0.749, 0.799] | no | 11.8% | 10.7% | 106.1 | 95.7 | 1.23 | 1.20 | 208.0 [185.0, 233.2] |

## Coverage by true-wait band (conditional on the outcome; not a guarantee)

| true wait (min) | n | raw | (a) additive | (b) pooled log | (c) Mondrian |
|---|---|---|---|---|---|
| <= 15 | 8292 | 0.704 | 0.817 | 0.760 | 0.765 |
| 16-60 | 5256 | 0.927 | 0.936 | 0.963 | 0.960 |
| 61-200 | 2312 | 0.397 | 0.412 | 0.546 | 0.551 |
| > 200 | 509 | 0.004 | 0.004 | 0.026 | 0.029 |

## Coverage by triage level

Groups with n below 100 are labelled insufficient evidence and are not used for the worst-group criterion.

| triage | n | raw | (a) additive | (b) pooled log | (c) Mondrian | note |
|---|---|---|---|---|---|---|
| 0 | 581 | 0.675 | 0.721 | 0.744 | 0.775 |  |
| 1 | 175 | 0.720 | 0.794 | 0.783 | 0.783 |  |
| 2 | 1588 | 0.720 | 0.787 | 0.774 | 0.755 |  |
| 3 | 5970 | 0.713 | 0.773 | 0.771 | 0.758 |  |
| 4 | 3509 | 0.730 | 0.787 | 0.795 | 0.801 |  |
| 5 | 468 | 0.712 | 0.780 | 0.791 | 0.818 |  |
| 7 | 613 | 0.656 | 0.700 | 0.747 | 0.744 |  |
| unknown | 3465 | 0.698 | 0.771 | 0.756 | 0.784 |  |

## Coverage by hospital

| calibration | hospitals | share below floor | min | p10 | median | p90 | max | median rows per hospital |
|---|---|---|---|---|---|---|---|---|
| raw quantiles (no calibration, reference) | 195 | 25.1% (floor 0.6) | 0.00 | 0.44 | 0.73 | 0.92 | 1.00 | 92 |
| (a) V3 additive CQR (hybrid_cqr) | 195 | 20.0% (floor 0.6) | 0.00 | 0.52 | 0.82 | 0.97 | 1.00 | 92 |
| (b) pooled LogCQR | 195 | 16.9% (floor 0.6) | 0.00 | 0.50 | 0.80 | 0.96 | 1.00 | 92 |
| (c) MondrianCQR by triage | 195 | 14.9% (floor 0.6) | 0.00 | 0.54 | 0.81 | 0.95 | 1.00 | 92 |

Per-hospital coverage is noisy at this many rows per hospital: read the spread and the share, not single hospitals.

## ACI replay (visits of each hospital in a fixed seeded order, serving window 300, alpha_t bounds [0.02, 0.5])

| calibration | replayed coverage [95% CI] | bound hits | hits per 1000 visits | hospitals with a hit | alpha_t range seen | mean width min |
|---|---|---|---|---|---|---|
| (a) V3 additive CQR (hybrid_cqr) (unbounded V3 update) | 0.806 [0.802, 0.809] | 219 | 13.4 | 12.8% | -0.050 to 0.600 | 101.1 |
| (b) pooled LogCQR | 0.804 [0.800, 0.808] | 136 | 8.3 | 17.4% | 0.020 to 0.500 | 127.8 |
| (c) MondrianCQR by triage | 0.804 [0.795, 0.812] | 168 | 10.3 | 18.5% | 0.020 to 0.500 | 123.9 |

For (a) the count is the number of visits on which the unbounded V3 update would have left the bounds; for (b) and (c) it is the number of visits on which the bounded update was clipped.

## Plain reading of the numbers

- (a) V3 additive CQR (hybrid_cqr): coverage 0.773 overall, 0.004 for true waits > 200 min (n = 509), 0.412 for 61-200 min.
- (b) pooled LogCQR: coverage 0.772 overall, 0.026 for true waits > 200 min (n = 509), 0.546 for 61-200 min.
- (c) MondrianCQR by triage: coverage 0.775 overall, 0.029 for true waits > 200 min (n = 509), 0.551 for 61-200 min.
- Coverage conditional on a long TRUE wait cannot be guaranteed: whichever calibration is used, ranges are built from information known at arrival, and the waits that turn out longest are the ones the model could not foresee. The numbers above are what was measured, not a promise.

## Notes

- Folds: GroupKFold by hospital (it has no randomness); the seed fixes the calibration-hospital split and the bootstrap.
- Calibrations (a)-(c) use a static calibration set with no window limit; the ACI replay uses the serving window.
- (a) reproduces hybrid_cqr (same code path) but on all 2019 hospitals as V4 allows, so its numbers differ from results/nhamcs/native/dev_cv.json, which excluded the 39 hospitals of the earlier final test.
- Coverage by true-wait band is conditional on the outcome: it shows where misses sit, it is not a calibration test, and no conformal method can guarantee it (Barber et al.).
- Metrics are unweighted (individual waits); no survey weights.
