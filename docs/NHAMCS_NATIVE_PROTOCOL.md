# NHAMCS native-schema evaluation: pre-registered protocol

**Data: REAL DATA, US emergency departments, CDC NHAMCS 2019 public-use file.** Nothing here describes an Indian
outpatient clinic or any specific hospital. Registered 2026-11-28 before any model was fitted. Its SHA-256 is stored in
`results/nhamcs/native/protocol_hash.json` and the final stage refuses to run if this file has changed. Do not edit this
file after registration; add a dated amendment section at the bottom instead. The format follows
`docs/EVALUATION_PROTOCOL.md` (the synthetic-data and 2026 clinic protocol) and reuses its verdict vocabulary.

## 0. Question

On real, heavy-tailed emergency-department waits, using only the columns the survey really has (no invented queue length
or staffing), (1) does our 80% range stay calibrated on hospitals the model has never seen, and (2) does any model beat
a naive baseline? "Nothing beats the baseline" is an acceptable, reportable outcome and will be reported as such.

What is known before modelling (descriptive, from `docs/` notes and the loader, not from any model): 16,369 visits with a
valid wait, 195 hospitals (median 92 visits each); wait median 15 min, mean 39.2, SD 74.7, p90 97, p99 343, max 1440; about
37% of log-wait variance is between hospitals; the per-visit columns explain about 3% of log-wait in-sample. There is no
queue length, staffing, consult-time or lab column. NHAMCS observes each sampled hospital for a random 4-week window, so
there is no reliable time order within a hospital and **no time-based split is used**.

## 1. Data and inputs

- Rows: `opd.data.nhamcs.load_visits()` (valid wait only: -9 blank and -7 "not seen by a provider" are excluded, as in the loader).
- Target: `wait_min`, minutes from arrival to first provider contact.
- Model inputs (fixed now): `region, metro, month, weekday, arrival_hour (plus its sine and cosine), age, sex, ambulance,
  triage, injury`. Missing codes become NaN; numeric NaN are median-imputed, categorical NaN become an "unknown" level (so
  "triage not recorded", 3,465 rows, is a level in its own right).
- Never used as an input: `hospital` (an unseen hospital has no identity), `weight`, `record_id`, `arrival_minute_of_day`
  (redundant with the hour). No column describing what happened after arrival exists in the loader.
- Unweighted metrics throughout: we predict individual waits. The survey weights (`PATWT`) would be needed for national
  estimates and are not used here; no national claim is made.

## 2. Split (by hospital, never by visit)

Visits from one hospital share a roster, a building and a 4-week window, so they are not independent.

1. **FINAL set:** 20% of hospitals, drawn at random **within each region** (stratified by `region`), numpy seed **20261128**
   (per region: `round(0.2 * hospitals in region)` hospitals; sorted hospital ids, one `default_rng(seed)` shuffle per region
   in region order). All of their visits are the final test. They are read **once** (section 7).
2. **DEVELOPMENT set:** the other 80% of hospitals. All model comparison and the selection rule use development only.
3. Development uses `sklearn.model_selection.GroupKFold(n_splits=5)` with the hospital as group. Every development hospital
   is in exactly one test fold; scores are pooled out-of-fold predictions.
4. Inner calibration split for the conformal range: inside every training set, 25% of the training hospitals (region-stratified,
   seed 20261128) are held back as the calibration set and the rest fit the model. Calibration hospitals are never in the
   fitting data and never in the test data.

## 3. Metrics

- **Primary: MAE in minutes of the headline estimate** (the single number a patient would be shown).
- Secondary: pinball loss at 0.1, 0.5 and 0.9 (for candidates that output those quantiles); 80% range empirical coverage
  **and** mean width, always together; the rate of under-estimating by 15 or more minutes (`estimate < actual - 15`).
- Diagnostics for the calibration question (descriptive, no threshold): range coverage by triage level, by region, by true-wait
  band (<=15, 16-60, 61-200, >200 min), and the spread of coverage across hospitals (share of hospitals below 0.60).
  Any slice with fewer than 30 rows is labelled "insufficient evidence".

## 4. Comparators and candidates (fixed now; no hyper-parameter search, no tuning on any split)

Baselines (fit on the training part only):
- `global_median`, `global_mean`, `median_by_triage` (median per triage level, "unknown" included; global median for an unseen level).
  For ranges, `global_median` and `median_by_triage` use the training 10th and 90th percentiles (global, respectively per triage level).

Candidates:
1. `ridge_log`: ridge regression (alpha 10) on `log1p(wait)`; inputs go through a scikit-learn `Pipeline` containing
   the imputer, scaler and one-hot encoder, so these are fit on the training rows only. Headline = `expm1` of the prediction.
   (Raw-minute ridge would predict the mean, a poor target for an MAE criterion on a skewed variable.) Point only.
2. `hgb_point`: HistGradientBoostingRegressor, absolute-error loss (targets the median), minutes. Point only.
3. `hgb_quantile`: three HistGradientBoostingRegressor quantile heads (0.1, 0.5, 0.9); headline = p50; range = [p10, p90] unadjusted.
4. `hybrid_cqr`: **linear base + boosted quantile residual heads + split-conformal CQR range.** Base = `ridge_log` in minutes;
   residual = wait - base; three HGB quantile heads (0.1, 0.5, 0.9) on the residual; headline = base + p50 residual (>= 0);
   sorted quantiles give the raw range; the range shown is widened by the CQR margin
   `q_hat = ceil((n+1)(1-alpha))/n` quantile of `max(p10 - y, y - p90)` on the calibration hospitals (alpha 0.2), using the
   project's `ConformalCQR` (`opd.calibration.conformal`) with the lower end floored at 0. The project's `HybridModel`
   expects queue features (patients ahead, doctors on duty, consult time, lab tests, distance) that NHAMCS lacks, so a small native
   equivalent is written in `src/opd/cli/nhamcs_native.py`. It follows the same recipe (linear baseline, quantile HGB residual
   heads, CQR) but drops the sign and monotone constraints, which have no meaning without those columns. The raw (uncalibrated)
   range of the same model is also reported as `hybrid_raw`, to show what the conformal step changes.

Fixed settings are in `config/nhamcs_native.yaml` (HGB: 200 iterations, learning rate 0.05, 15 leaves, minimum 40 rows per
leaf, L2 1.0, no early stopping, seed 20261128).

## 5. Uncertainty, verdicts

- For candidate A versus baseline B on identical rows, `d_i = |err_A,i| - |err_B,i|` (negative = A better).
- **95% CI of the mean of d by HOSPITAL-BLOCK (cluster) bootstrap:** resample whole hospitals with replacement, keep all their
  visits, recompute the visit-weighted mean (sum of d over resampled visits divided by their count); **10,000 resamples**,
  seed **20261128**, 2.5th and 97.5th percentiles. Coverage and MAE CIs use the same bootstrap.
- Verdicts, exactly as `docs/EVALUATION_PROTOCOL.md` section 2.3:
  - **BETTER**: CI upper < 0 **and** relative MAE improvement >= 5%.
  - **WORSE**: CI lower > 0.
  - **NO DETECTABLE DIFFERENCE**: anything else. The CI half-width is reported as "differences smaller than X min cannot be detected".
- The 5% threshold and the [0.70, 0.90] band are project conventions, not industry values.

## 6. Selection rule (development results only, frozen before the final stage)

1. Candidates for the headline: `ridge_log`, `hgb_point`, `hgb_quantile`, `hybrid_cqr`.
2. The **selected candidate** is the one with the lowest pooled out-of-fold development MAE. Ties within 0.1 min go to the
   earlier in the list above (simpler first).
3. The selection is a selection, not a claim. Whether the selected candidate beats the baseline is judged by the verdict
   against `median_by_triage` (and `global_median`) on the **final** hospitals, not on development.
4. The range model for the calibration question is **`hybrid_cqr`, fixed in advance** (it is the only candidate with a conformal
   range). If the selected candidate has a range of its own, it is reported too.
5. Nothing is revisited after the final stage; a failed criterion is not redefined.

## 7. Success criteria (judged once, on the final hospitals)

- **(S1) Calibration:** the empirical coverage of the `hybrid_cqr` 80% range on the final hospitals lies in **[0.70, 0.90]**.
  Failure is reported, with how far off it is and for which kinds of visits.
- **(S2) Accuracy:** report whether the selected candidate (and, descriptively, every other candidate) is **BETTER** than
  `median_by_triage`. The primary claim is about the selected candidate only; the others are descriptive, the final stage
  makes no further choice from them.
- **Acceptable outcomes:** coverage out of band, and/or "nothing beats the baseline", are acceptable and will be reported as such.

**Final-stage discipline.** `python -m opd.cli.nhamcs_native --stage final` reads the final hospitals once. It refuses
(exit code 3) if `results/nhamcs/native/final_test.json` exists unless `--rerun-reason "<why>"` is given (logged), refuses
(exit code 2) if this protocol differs from its registered hash or if the development result is missing, and records the
SHA-256 of this protocol and of the source files it used. Hyper-parameters are not changed after the development stage.

## 8. Test of an assumption: the "typo rule" does not apply to this data

The clinic project's cleaning (`config/data.yaml`: `target_typo_threshold: 200`, `target_typo_divisor: 10`) divides any
labelled wait above 200 minutes by 10, because in that data such values were assumed to be typing errors. In NHAMCS those
are **real long waits**: the file records 509 of 16,369 valid waits above 200 minutes (3.1%) and 52 above 600 minutes (0.3%),
up to 1,440 (24 h). Applying the rule would silently shrink 509 genuine waits (about 28% of all waiting minutes in the file) and would
remove exactly the tail whose calibration is being tested. **The rule must NOT be applied here, and is not.** The CLI recounts
these numbers from the loaded data and writes them into `dev_cv.json`; no other cleaning is applied beyond the loader's
exclusion of invalid waits.

## 9. Limits stated in advance

- A sample of US EDs in 2019 with one 4-week window each: it tests the method on real, skewed data, not any hospital's queue.
- With about 40 final hospitals the CIs are wide; per-hospital differences are large (37% of log-variance), so coverage can be
  off for a new hospital even if the pooled number looks fine. Hospital-level coverage spread is reported for that reason.
- The conformal guarantee assumes exchangeability; visits of a new hospital are not exchangeable with those of the calibration
  hospitals, so a gap between nominal and observed coverage is possible and is part of what is tested.
