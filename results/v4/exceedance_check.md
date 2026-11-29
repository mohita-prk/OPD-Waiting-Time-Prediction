# V4 exceedance check: P(wait > t) and the long-wait warning

**REAL DATA: US emergency departments, CDC NHAMCS 2019, development data (not an Indian outpatient clinic, not any specific hospital)**

Development data only: NHAMCS 2019, 16369 visits with a recorded wait, 195 hospitals. The sealed final-test years (2020-2022) and `synth_v2` are not used here. Nothing in this file describes an Indian outpatient clinic. Generated from `exceedance_check.json` only; nothing was tuned (thresholds, the 0.2 warning level and the classifier settings come from `config/v4/*.yaml`; 200 minutes is an extra reported threshold).

Method: 5-fold grouped cross-validation by hospital; in each training set 25.0% of the hospitals (stratified by region, seed 20261128) are held back: the classifiers and the range model never see them, and they calibrate (isotonic maps; Mondrian log-CQR margin by triage for the shown range). One HistGradientBoostingClassifier per threshold on the native NHAMCS features (age, hour, month, region, metro, weekday, sex, ambulance, triage, injury). Scores are pooled over the out-of-fold test rows and are unweighted. Confidence intervals: hospital-cluster bootstrap, 10000 resamples, seed 20261128, **conditional on the fitted calibration draw (hospital-cluster bootstrap; the hospitals held back for calibration are not resampled)**.

## What this can and cannot show

- NHAMCS has NO queue columns (no patients ahead, no staffing, no consult time). The classifiers see only who the patient is and when they arrived, so discrimination between long and short waits is expected to be weak. The numbers below are what they are; nothing here was tuned to improve them.
- A probability is a way to communicate the tail, not a guarantee for any patient. Coverage for waits that turn out long cannot be guaranteed by any distribution-free method (protocol section 1).
- Hospitals are not exchangeable; the hospital-cluster intervals have about 195 clusters and understate the uncertainty from the calibration draw.

## Discrimination and Brier score

AUC: probability that a random visit with a wait above t gets a higher predicted probability than one without (0.5 = no discrimination). Brier skill: 1 - Brier / Brier of the reference that always predicts the TRAINING base rate of that fold (0 = no better than the base rate, negative = worse). 'clamped' is what the API serves (after the range clamp).

| threshold (min) | n above | base rate | AUC clamped [95% CI] | AUC raw [95% CI] | Brier raw | Brier clamped | Brier of base rate | skill raw [95% CI] | skill clamped [95% CI] | verdict (skill clamped) |
|---|---|---|---|---|---|---|---|---|---|---|
| 60 | 2821 of 16369 | 17.2% | 0.577 [0.532, 0.620] | 0.566 [0.521, 0.611] | 0.1491 | 0.1488 | 0.1428 | -0.0441 [-0.1093, 0.0073] | -0.0421 [-0.1075, 0.0098] | not distinguishable from the base rate (CI includes 0) |
| 120 | 1245 of 16369 | 7.6% | 0.592 [0.542, 0.640] | 0.592 [0.542, 0.640] | 0.0719 | 0.0717 | 0.0703 | -0.0220 [-0.0695, 0.0172] | -0.0201 [-0.0657, 0.0179] | not distinguishable from the base rate (CI includes 0) |
| 200 (extra) | 509 of 16369 | 3.1% | 0.624 [0.565, 0.678] | 0.624 [0.565, 0.677] | 0.0306 | 0.0305 | 0.0301 | -0.0152 [-0.0354, -0.0006] | -0.0110 [-0.0285, 0.0018] | not distinguishable from the base rate (CI includes 0) |

Effect of the clamp (the range-consistency rule; p >= 0.9 when t <= low, p <= 0.1 when t >= high, then non-increasing in t):

| threshold (min) | share of rows changed by the clamp | mean P raw | mean P clamped | observed rate |
|---|---|---|---|---|
| 60 | 15.8% | 0.1872 | 0.1836 | 0.1723 |
| 120 | 5.5% | 0.0871 | 0.0856 | 0.0761 |
| 200 | 1.2% | 0.0341 | 0.0335 | 0.0311 |

## Reliability by decile of predicted probability (clamped, as served)

Rows are ranked by predicted probability and cut into ten groups of equal size; tied scores can fall in neighbouring groups. n per group is shown.

Threshold 60 min:

| decile | n | mean predicted | observed rate | predicted range |
|---|---|---|---|---|
| 1 | 1637 | 0.086 | 0.112 | 0.000 to 0.100 |
| 2 | 1637 | 0.100 | 0.149 | 0.100 to 0.100 |
| 3 | 1637 | 0.119 | 0.141 | 0.100 to 0.121 |
| 4 | 1637 | 0.134 | 0.170 | 0.121 to 0.141 |
| 5 | 1637 | 0.144 | 0.136 | 0.142 to 0.147 |
| 6 | 1636 | 0.170 | 0.173 | 0.147 to 0.191 |
| 7 | 1637 | 0.191 | 0.170 | 0.191 to 0.191 |
| 8 | 1637 | 0.199 | 0.179 | 0.191 to 0.205 |
| 9 | 1637 | 0.240 | 0.222 | 0.205 to 0.307 |
| 10 | 1637 | 0.453 | 0.272 | 0.307 to 1.000 |

Threshold 120 min:

| decile | n | mean predicted | observed rate | predicted range |
|---|---|---|---|---|
| 1 | 1637 | 0.024 | 0.027 | 0.000 to 0.038 |
| 2 | 1637 | 0.044 | 0.065 | 0.038 to 0.047 |
| 3 | 1637 | 0.052 | 0.068 | 0.047 to 0.055 |
| 4 | 1637 | 0.057 | 0.082 | 0.055 to 0.058 |
| 5 | 1637 | 0.065 | 0.056 | 0.058 to 0.078 |
| 6 | 1636 | 0.078 | 0.079 | 0.078 to 0.079 |
| 7 | 1637 | 0.079 | 0.081 | 0.079 to 0.079 |
| 8 | 1637 | 0.088 | 0.065 | 0.079 to 0.093 |
| 9 | 1637 | 0.113 | 0.097 | 0.093 to 0.135 |
| 10 | 1637 | 0.256 | 0.140 | 0.135 to 0.444 |

Threshold 200 min:

| decile | n | mean predicted | observed rate | predicted range |
|---|---|---|---|---|
| 1 | 1637 | 0.007 | 0.011 | 0.000 to 0.014 |
| 2 | 1637 | 0.016 | 0.018 | 0.014 to 0.018 |
| 3 | 1637 | 0.020 | 0.024 | 0.018 to 0.021 |
| 4 | 1637 | 0.025 | 0.016 | 0.021 to 0.025 |
| 5 | 1637 | 0.026 | 0.029 | 0.025 to 0.030 |
| 6 | 1636 | 0.031 | 0.033 | 0.030 to 0.032 |
| 7 | 1637 | 0.033 | 0.038 | 0.032 to 0.035 |
| 8 | 1637 | 0.036 | 0.041 | 0.035 to 0.037 |
| 9 | 1637 | 0.042 | 0.057 | 0.037 to 0.057 |
| 10 | 1637 | 0.099 | 0.045 | 0.057 to 0.235 |

## The long-wait warning: P(wait > 120) >= 0.2 (clamped probability)

Warning rate: 6.2% of visits (1009 of 16369; 95% CI 3.5% to 9.1%). Sensitivity: share of the visits with a long wait that got the warning. Positive predictive value (PPV): share of warned visits whose wait was long.

| true wait above (min) | visits with a long wait | warned | true positives | missed | false alarms | prevalence | sensitivity [95% CI] | PPV [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 120 | 1245 | 1009 | 161 | 1084 | 848 | 7.6% | 0.129 [0.060, 0.206] | 0.160 [0.088, 0.246] |
| 200 | 509 | 1009 | 68 | 441 | 941 | 3.1% | 0.134 [0.042, 0.235] | 0.067 [0.023, 0.128] |

## Plain reading (generated from the numbers above)

- More than 60 min: AUC 0.577 (0.5 means no discrimination); Brier skill -0.0421 versus always predicting the training base rate: not distinguishable from the base rate (CI includes 0).
- More than 120 min: AUC 0.592 (0.5 means no discrimination); Brier skill -0.0201 versus always predicting the training base rate: not distinguishable from the base rate (CI includes 0).
- More than 200 min: AUC 0.624 (0.5 means no discrimination); Brier skill -0.0110 versus always predicting the training base rate: not distinguishable from the base rate (CI includes 0).
- The warning against true waits above 120 min: it flags 6.2% of visits, catches 12.9% of the long waits (misses 1084 of 1245), and 16.0% of the warned visits had a long wait (2.10 times the prevalence).
- The warning against true waits above 200 min: it flags 6.2% of visits, catches 13.4% of the long waits (misses 441 of 509), and 6.7% of the warned visits had a long wait (2.17 times the prevalence).

## Fold information

| fold | train rows | test rows | test hospitals | fitting hospitals | calibration hospitals | calibration rows |
|---|---|---|---|---|---|---|
| 1 | 13099 | 3270 | 40 | 115 | 40 | 3530 |
| 2 | 13088 | 3281 | 38 | 117 | 40 | 3198 |
| 3 | 13091 | 3278 | 38 | 118 | 39 | 3276 |
| 4 | 13098 | 3271 | 38 | 117 | 40 | 3208 |
| 5 | 13100 | 3269 | 41 | 115 | 39 | 3456 |

## Limits

- US emergency departments, one 4-week window per hospital; not an Indian outpatient clinic and not any specific hospital.
- Unweighted; no survey weights. No queue information exists, so a clinic model with queue features is not tested here.
- Confidence intervals conditional on the fitted calibration draw (hospital-cluster bootstrap; the hospitals held back for calibration are not resampled).
- The 0.2 warning level and the thresholds were fixed in `config/v4/serving.yaml` before this check and were not tuned on it.

