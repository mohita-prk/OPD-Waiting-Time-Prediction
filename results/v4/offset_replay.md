# V4 offset replay (S4): unit offsets and cold start, secondary analysis

**REAL DATA: US emergency departments, CDC NHAMCS 2019, development data (not an Indian outpatient clinic, not any specific hospital)**

Development data only: NHAMCS 2019, 16369 visits with a recorded wait, 195 hospitals. The sealed final-test years (2020-2022) and `synth_v2` are not used. Nothing here describes an Indian outpatient clinic. Generated from `offset_replay.json` only; nothing was tuned (values come from `config/v4/*.yaml`).

## What this is, and what it is not

- It is the pre-specified SECONDARY analysis of Amendment V4-1 (iii). It is NOT the section 7.4 criterion: 7.4 stays the static, cold-start grouped cross-validation (Amendment V4-1 (ii)) and no arm here is used for eligibility.
- It assumes the visits of one hospital are exchangeable in time (NHAMCS has no day of month), so the replay order is a seeded random order (seed 20261128).
- The state is per hospital and starts empty, so every hospital begins as a cold start (offset 0, pooled margin where its group is small). This models one deployment per site: the serving calibration keys carry no unit.
- Order of operations: offset on all three log quantiles, then the Mondrian log margin by triage, then bounded ACI; the stored score is computed on the offset-adjusted quantiles. Offset = k * EWMA(log residual of the pre-offset median), k = n r / (n r + 1), unit = hospital.

## The variance-component ratio r

r = tau^2 / sigma^2 on ALL development hospitals (outer out-of-fold residuals): **0.6547** (tau^2 0.7446, sigma^2 1.1374, n0 83.9, 195 hospitals, 16369 residuals). This is the value written to `shrinkage_r.json` and frozen for S5 and S7.

| fold | r used in the replay | training hospitals | tau^2 | sigma^2 | test hospitals | test rows |
|---|---|---|---|---|---|---|
| 1 | 0.6868 | 155 | 0.7665 | 1.1159 | 40 | 3270 |
| 2 | 0.6544 | 157 | 0.7445 | 1.1378 | 38 | 3281 |
| 3 | 0.5494 | 157 | 0.6500 | 1.1832 | 38 | 3278 |
| 4 | 0.7337 | 157 | 0.8378 | 1.1419 | 38 | 3271 |
| 5 | 0.5617 | 154 | 0.6428 | 1.1445 | 41 | 3269 |

Each fold's r comes from that fold's TRAINING hospitals' out-of-fold residuals only; the test hospitals' residuals are never used for r.

## Results (95% CI, hospital-cluster bootstrap, conditional on the fitted calibration draw)

| arm | marginal coverage [95% CI] | worst triage group (n >= 100) | hospitals below 0.60 (median rows per hospital) | mean width min | width ratio vs (i) | interval score [95% CI] | MAE of the median, min [95% CI] |
|---|---|---|---|---|---|---|---|
| (i) no offsets | 0.815 [0.791, 0.838] | 0.799 (triage 7, n = 613) | 12.3% (92) | 119.4 | 1.000 | 207.6 [186.0, 231.7] | 33.51 [29.52, 37.84] |
| (ii) offsets | 0.891 [0.876, 0.905] | 0.843 (triage 7, n = 613) | 3.1% (92) | 160.3 | 1.343 | 208.1 [182.6, 235.8] | 28.92 [25.44, 32.60] |
| (iii) offsets + ACI | 0.854 [0.847, 0.862] | 0.821 (triage 7, n = 613) | 1.5% (92) | 131.5 | 1.101 | 185.7 [162.7, 210.3] | 28.92 [25.44, 32.60] |

Paired MAE difference against arm (i) (negative = better; verdict rule of protocol section 6: BETTER needs the CI upper bound below 0 and a relative gain of at least 5.0%):

| arm | MAE difference min [95% CI] | relative change | verdict | CI half-width min |
|---|---|---|---|---|
| (ii) offsets | -4.584 [-5.770, -3.520] | -13.7% | BETTER | 1.125 |
| (iii) offsets + ACI | -4.584 [-5.770, -3.520] | -13.7% | BETTER | 1.125 |

NO DETECTABLE DIFFERENCE means differences smaller than the CI half-width cannot be detected.

## The hospital criterion, stated factually

The share of hospitals with coverage below 0.60 must be at most 10.0% for section 7.4. In this secondary analysis:

- (i) no offsets: 12.3% of hospitals below the floor; the criterion is NOT MET (reported for information; marginal coverage 0.815, in band yes; worst triage group met).
- (ii) offsets: 3.1% of hospitals below the floor; the criterion is MET (reported for information; marginal coverage 0.891, in band no; worst triage group met).
- (iii) offsets + ACI: 1.5% of hospitals below the floor; the criterion is MET (reported for information; marginal coverage 0.854, in band no; worst triage group met).

## Coverage by the number of prior visits seen at the hospital

Visit index within the hospital's replay order (0 = the first visit, a cold start). Descriptive; no CI.

| prior visits | n visits | (i) no offsets coverage | (ii) offsets coverage | (iii) offsets + ACI coverage | mean abs log offset (arms ii, iii) |
|---|---|---|---|---|---|
| 0 | 195 | 0.800 | 0.800 | 0.800 | 0.000 |
| 1-4 | 762 | 0.823 | 0.870 | 0.878 | 0.526 |
| 5-19 | 2813 | 0.811 | 0.881 | 0.882 | 0.647 |
| 20+ | 12599 | 0.816 | 0.896 | 0.847 | 0.690 |

## Coverage by true-wait band

Conditional on the outcome: it shows where misses sit; it is not a calibration test and no conformal method can guarantee it (Barber et al.).

| true wait (min) | n | (i) no offsets | (ii) offsets | (iii) offsets + ACI |
|---|---|---|---|---|
| <= 15 | 8292 | 0.800 | 0.881 | 0.841 |
| 16-60 | 5256 | 0.987 | 0.970 | 0.941 |
| 61-200 | 2312 | 0.645 | 0.833 | 0.795 |
| > 200 | 509 | 0.053 | 0.497 | 0.440 |

## Size of the offsets and the missing cap

Mean absolute log offset 0.666; median 0.562, 90th percentile 1.383, 99th percentile 2.131, maximum 2.784 (a factor of 16.18 on wait + 1 minute). 1.2% of visits had offset exactly 0 (a hospital's first visit).

**Risk.** No cap on the offset is pre-registered and none is added. The offset is k times a mean of raw log residuals, so a unit whose first outcomes are unusual (a surge, a data-entry error, a few very long waits) shifts all its ranges until the EWMA recovers, and k rises towards 1 as outcomes accumulate. The shrinkage only limits this for units with few outcomes.

ACI (arm iii): 173 bound hits (10.6 per 1000 visits), 12.3% of hospitals with at least one; 100.0% of visits used the group (triage) margin.

## Notes

- This is the Amendment V4-1 (iii) secondary analysis, not the section 7.4 criterion; section 7.4 stays the static, cold-start grouped CV.
- It assumes exchangeable visit order within a hospital (NHAMCS has no day of month). The per-hospital state models ONE deployment per site; the serving calibration keys carry no unit.
- Hospital-cluster bootstrap intervals are CONDITIONAL ON THE FITTED CALIBRATION DRAW: they resample test hospitals only and understate the uncertainty from which hospitals calibrated (Amendment V4-1 (vi)).
- Arms (i) and (ii) use a static calibration set; arm (iii) uses the serving window and updates it, so (iii) vs (ii) mixes the effect of ACI with the effect of the moving window.
- Calibration scores of the training hospitals are computed WITHOUT offsets (they have no replay history); the offset-adjusted score joins the window only for the replayed hospital.
- The median of an arm is its median quantile as shown: arm (i) the model's p50, arms (ii) and (iii) the p50 after the offset. MAE is in minutes.
- No cap on the offset is pre-registered and none is applied: a hospital whose first visits are extreme can move its whole range. The offset size is reported above.
- Metrics are unweighted (individual waits); no survey weights.
