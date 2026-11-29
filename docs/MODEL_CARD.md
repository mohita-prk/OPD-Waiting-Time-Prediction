# Model card: OPD Pulse waiting-time estimator

Follows the section list of Mitchell et al., "Model Cards for Model Reporting". Every number below is copied from a result file; the last table says which file and which path. No number is computed for this card.

**Synthetic data.** Synthetic data underlies everything in this card. The 1,300 labelled rows and the 250 unlabelled rows are described in `docs/DATASHEET.md`; the generator that made them is unknown, and no real hospital, patient or clinician is involved. Nothing here is a statement about real-world accuracy, safety or fairness.

## 1. Model details

- Name and version: OPD Pulse (`opd-pulse`), version 3.0.0 (`pyproject.toml`). The serving API reports the version recorded in the model manifest.
- Type: a hybrid regression model for the waiting time in minutes.
  1. A sign-guarded linear baseline (the "physics" part: queue length, doctors on duty, consultation time and similar inputs).
  2. Three HistGradientBoosting quantile heads (p10, p50, p90) fitted on the residual of the baseline.
  3. A conformal range built from calibration residuals, shown as an 80% range.
  4. A per-wing online correction learned from staff feedback (capped at plus or minus 60 minutes, `config/serving.yaml`).
  5. An adaptive conformal step (the "gamma" in the recipe name) that widens or narrows the range when recent outcomes fall outside it.
- The headline estimate is the p50 moved a quarter of the way towards the p90, so it leans towards the longer wait (`config/serving.yaml`, `headline_blend`).
- Deployed recipe on the real data: `v2_g0.05` (recipe `v2`, adaptive conformal step 0.05), chosen by the pre-registered rule on April to July (`results/evaluation/selection.json`, `chosen`). On the generated Synthetic data set the same rule chose `refit_g0.005` (`results/evaluation/final_test_synthetic.json`, `deployed`).
- Fallback: a Gamma GLM is stored beside the main model and used if the main model raises or returns a non-finite or non-positive value (`src/opd/models/glm_fallback.py`).
- Inputs (all known when the patient asks): patients_ahead, doctors_on_duty, arrival_hour, avg_consult_min, lab_tests_pending, distance_km, department, wing, and an optional visit date. Not inputs: record id, source, the target, the target before typo correction (`results/eda/eda.md`, leakage table).
- Developer contact: the repository owners. The code is a demo; there is no support commitment.

## 2. Intended use

- Primary use: show a patient in a **Synthetic data** outpatient department demo an advisory waiting estimate with an 80% range, labelled "estimate only", with the staff able to enter the real wait afterwards.
- Primary users: a demo audience and the project team.
- Out of scope, and not to be attempted with this model: clinical triage or prioritising patients, decisions about anyone's care, use in any real hospital, use as a staffing or performance measure for real staff, and quoting any figure in this card as real-world performance. Real data would first need a privacy review and local validation.

## 3. Factors

- Relevant factors reported: wing (Old Wing, New Wing, Annexe) and department (General, Orthopaedics, Paediatrics), month, and queue length. Queue length matters most: patients_ahead averaged 38.564 in January to June and 75.08 in July and August, and the mean wait moved from 72.8 minutes to 111.23 minutes (`results/eda/eda.json`).
- Not reported: anything about patients themselves (age, sex, language, income). The data has no such fields, so **no fairness claim of any kind is made**.

## 4. Metrics

Primary metric: mean absolute error (MAE) in minutes of the headline estimate. Secondary: empirical coverage of the 80% range together with its mean width, and the rate of telling the patient a wait that is more than 15 minutes too short. Every metric is shown with its 95% confidence interval from a circular block bootstrap over calendar days (block 3 days, 10,000 resamples, seed 20261126). A comparison is called BETTER only if the interval lies below zero and the relative gain is at least 5%; WORSE if the interval lies above zero; otherwise NO DETECTABLE DIFFERENCE (`docs/EVALUATION_PROTOCOL.md`, section on uncertainty).

## 5. Evaluation data and the pre-registered protocol

- The protocol was written and hashed before any modelling change (`docs/EVALUATION_PROTOCOL.md`; the append-only `results/evaluation/ledger.json` records the hashes, the months read and each run).
- Honesty statement from the protocol: every labelled month, January to August, had already influenced a decision or been looked at. So **August is a "single-use, previously-seen final month", not an independent test.** It was read once, by one frozen script; a second run was refused by design.
- Real final month (August, n=159, Synthetic data): `results/evaluation/final_test.json`.
- Untouched generated months 11 and 12 (n=2414, Synthetic data) were read once after the selection was frozen (`results/evaluation/final_test_synthetic.json`). They were generated with a regime that no real month shows, on purpose, so they test the method, not a hospital.
- A real untouched test would need labels for September; none exist.

### 5A. Real final month, August (Synthetic data, n=159)

| Model | MAE [95% CI] | 80% range coverage [95% CI] | Mean width (min) | Told too short |
|---|---|---|---|---|
| Chosen model (`v2_g0.05`) | 7.67 [6.93, 8.42] | 79.9% [74.5%, 86.0%] | 25.57 | 4.4% |
| v2 as shipped originally | 8.18 [7.54, 8.88] | 94.3% [90.5%, 98.1%] | 37.78 | 3.1% |
| Old HGB (no range) | 7.03 [6.19, 7.82] | not produced | not produced | 8.8% |
| Old random forest | 8.34 [7.06, 9.46] | not produced | not produced | not reported here |
| Scaled Ridge | 8.93 [7.30, 10.52] | not produced | not produced | not reported here |
| Previous-month wing mean | 25.45 [23.41, 27.38] | not produced | not produced | not reported here |
| Training median | 39.76 [35.34, 43.10] | not produced | not produced | not reported here |

Comparisons (A minus B in minutes; negative means A is better):

| Comparison | Delta MAE [95% CI] | Verdict (file) |
|---|---|---|
| chosen model vs old HGB | +0.64 [-0.49, +1.75] | NO DETECTABLE DIFFERENCE |
| chosen model vs old random forest | -0.66 [-1.81, +0.57] | NO DETECTABLE DIFFERENCE |
| chosen model vs scaled Ridge | -1.26 [-2.80, +0.29] | NO DETECTABLE DIFFERENCE |
| chosen model vs previous-month wing mean | -17.77 [-19.43, -16.05] | BETTER |
| chosen model vs training median | -32.09 [-35.28, -27.92] | BETTER |
| **v2 as shipped originally vs old HGB** | +1.15 [+0.10, +2.26] | **WORSE** |

Reading, in plain words:

- On the real final month the chosen model is **not detectably different** from the old HGB. Its point estimate of the error is slightly higher than HGB's (7.67 against 7.03). Differences smaller than about 1.12 minutes cannot be detected on this data. The verdict was the same at block lengths 1, 3 and 7.
- The original v2 model, as it was shipped, was **WORSE** than the old HGB on this month. Under the pre-registered rule the earlier claim that v2 beats the old models is withdrawn; the protocol's own statement is "v2 FAILS against the old model on the final month".
- The chosen model's range is much tighter than the shipped v2 range (width 25.57 against 37.78 minutes) and its coverage, 79.9%, is close to the nominal 80%. The 95% interval of that coverage runs from 74.5% to 86.0%.
- The four pre-registered success criteria for the chosen model all passed on August (not worse than HGB: NO DETECTABLE DIFFERENCE; better than the previous-month wing mean: BETTER; coverage inside the band with last decision-month coverage of 78.0%; no wing with n of 30 or more below the coverage floor). These criteria are weak: the wing that matters most, New Wing, is exempt because it has only 28 visits (section 7).

### 5B. Untouched generated months 11 and 12 (Synthetic data, n=2414)

| Model | MAE [95% CI] | 80% range coverage [95% CI] |
|---|---|---|
| Chosen model (`refit_g0.005`) | 8.59 [8.38, 8.82] | 80.2% [78.6%, 81.8%] |
| v2 as shipped originally | 8.92 [8.73, 9.12] | 79.7% [78.2%, 81.0%] |
| Old HGB | 8.22 [7.99, 8.47] | not produced |
| Scaled Ridge | 7.42 [7.18, 7.66] | not produced |

| Comparison | Delta MAE [95% CI] | Verdict |
|---|---|---|
| chosen model vs old HGB | +0.37 [+0.20, +0.57] | WORSE |
| chosen model vs scaled Ridge | +1.18 [+0.96, +1.39] | WORSE |

- On the months nobody had read, the chosen model was **WORSE** than the old HGB and **WORSE** than the scaled Ridge. The pre-registered criterion "not worse than HGB" **FAILED**, so "all criteria pass" is false. The failed criterion is not redefined after the fact. The other three criteria passed.
- The range itself behaved: coverage 80.2% against a nominal 80%.
- These months and the result are consumed. Any follow-up experiment needs a new amendment and new untouched months.
- The cause is a hypothesis, not a finding: the gradient-boosted residual may have learned patterns specific to the July and August surge. This was not tested.

### 5C. Decision months, April to July (seen, used for choosing; not a test)

On the decision months the chosen recipe had MAE 5.43 against 8.52 for the old HGB, with difference -3.09 [-4.70, -1.69], verdict BETTER (`selection.json`, `gate`). This is the figure that let the recipe through the promotion gate. It is shown only for completeness: those months chose the recipe, and August showed that the advantage did not carry over.

### 5D. Post-hoc re-reading of the original v2 benchmark (seen windows)

`results/evaluation/v2_reassessment.json` re-reads the original v2 benchmark, April to August, with confidence intervals. It is labelled "POST HOC: protocol applied after the fact; all windows previously seen". It is not a test.

- Pooled over all five months, v2 minus HGB was -2.33 [-3.75, -1.10] (BETTER), but that advantage comes mainly from July, the first surge month. For August alone it was +1.02 [-0.09, +2.18], NO DETECTABLE DIFFERENCE.
- **July coverage of the 80% range in the original v2 benchmark was 63.1% [55.4%, 70.3%]**, well under 80%. For August the same model covered 93.7% [90.0%, 97.6%], too wide.

## 6. Training data

See `docs/DATASHEET.md`. In short: 1,300 labelled Synthetic data rows, January to August 2026 (months 1 to 6 baseline, months 7 and 8 surge), cleaned by the v3 rules, plus 250 September rows without labels. The generator and the raw files are not available.

## 7. Quantitative analyses (slices)

Slices from the real final month. Any slice with n below 30 is labelled "insufficient evidence": a number computed on it is not a finding.

| Wing | n | MAE | Coverage | Note |
|---|---|---|---|---|
| Annexe | 45 | 6.67 | 84.4% | |
| New Wing | 28 | 12.14 | 57.1% | insufficient evidence (n < 30) |
| Old Wing | 86 | 6.75 | 84.9% | |

| Department | n | MAE | Coverage | Note |
|---|---|---|---|---|
| General | 26 | 7.82 | 76.9% | insufficient evidence (n < 30) |
| Orthopaedics | 75 | 7.66 | 77.3% | |
| Paediatrics | 58 | 7.62 | 84.5% | |

New Wing has the largest error and the lowest coverage, 57.1%, below the 80% target. With only 28 visits this is insufficient evidence, but it is also the pattern in the ten largest errors of the month (all but two of the ten are New Wing). It is a warning, not a conclusion. The interval for these slices is not computed in the result file, so none is quoted here.

Slices from the untouched generated months (Synthetic data): Paediatrics coverage 73.8% (n=859) and Annexe coverage 76.2% (n=744), both under 80%.

These slice tables do not support any fairness claim. They describe wings and departments of a generated data set.

## 8. Ethical considerations

- All data is generated. No personal data is used, stored or logged: the API logs events, the model version and the estimate, never the request fields (checked by `tests/api/test_logging.py`). The one stored table, `prediction_log`, is kept for the demo only (see `docs/DATASHEET.md`).
- Risk of false reassurance: a patient could treat the estimate as a promise. The interface shows a range and says "estimate only"; a banner says the data is synthetic.
- No fairness analysis exists and none is claimed. The data has no attributes about people.
- Risks and owners are listed in `docs/RISK_REGISTER.md`.

## 9. Caveats and recommendations

- Do not use the numbers in this card as real-world performance. Do not use the model for any real decision.
- Use the range, not the point estimate. Do not claim the model beats the old models: on the real final month the chosen model is not detectably different from HGB, and on the untouched generated months it is worse.
- Before any real use: obtain real labelled data under a privacy review, run a new pre-registered test on months nobody has read, and look at slices with enough visits.
- A simpler model is a serious alternative: the scaled Ridge was better on the untouched generated months and not detectably different on the real final month.

## 10. Known failures

1. **July coverage in the original v2.** The 80% range covered 63.1% in July (section 5D), the first month of the surge.
2. **The August verdict.** The original v2 was WORSE than HGB; the chosen model is not detectably different (section 5A). August was already seen, so even this is not independent evidence.
3. **The stale-month design.** In evaluation the calibration month is the month before the test month, so after a regime change the calibration residuals describe the old regime until the adaptive step catches up. A refit recipe meant to reduce this gave no gain on the decision months (MAE 5.42 against 5.38 for the same step setting of zero, `selection.json`), so this explanation is not supported there.
4. **Shift failure on generated months.** In the untouched months with a new regime the chosen model was WORSE than HGB and than the scaled Ridge (section 5B), and the pre-registered criterion failed.
5. **Department shocks are not corrected.** The online correction is learned per wing, not per department. In the generated months with a paediatric shock, Paediatrics coverage was 73.8% and the model did not correct for it.
6. **Small slices.** New Wing has n=28 and 57.1% coverage on the real final month (section 7).

## 11. Human oversight and degraded modes

- Advisory only: the estimate is shown with a range and "estimate only"; a person decides what to do with it.
- Staff feedback: the true wait is entered through `POST /feedback`, which needs the staff key (`X-API-Key`). `/metrics`, `/shadow` and `/model` need it too; `/predict` is public. Only a hash of each valid key is configured.
- Fallback model: the Gamma GLM answers if the main model fails or returns an invalid value, and the response reports which model answered.
- Database down: predictions continue without live corrections and with a warning in the response; the log records wait in an outbox file and are replayed later. If the pod holding the outbox is deleted during an outage, those records are lost (`results/k8s/README.md`).
- A model file whose manifest hash or scikit-learn version does not match is refused at load.

## Where each number comes from

Paths use "/" between keys and a number for a list position (for example `mae_ci/0` is the first number of the interval). A percentage in the card is the file's fraction times 100. The test `tests/e2e/test_docs_present.py` checks every row of this table against the named file.

| Number as written | File | JSON path |
|---|---|---|
| 0.05 | `results/evaluation/final_test.json` | `deployed/gamma` |
| 0.005 | `results/evaluation/final_test_synthetic.json` | `deployed/gamma` |
| 38.564 | `results/eda/eda.json` | `labelled/shift_jan_jun_vs_jul_aug/patients_ahead/mean_jan_jun` |
| 75.08 | `results/eda/eda.json` | `labelled/shift_jan_jun_vs_jul_aug/patients_ahead/mean_jul_aug` |
| 72.8 | `results/eda/eda.json` | `labelled/target/jan_jun/mean` |
| 111.23 | `results/eda/eda.json` | `labelled/target/jul_aug/mean` |
| 7.67 | `results/evaluation/final_test.json` | `models/champion/mae` |
| 6.93 | `results/evaluation/final_test.json` | `models/champion/mae_ci/0` |
| 8.42 | `results/evaluation/final_test.json` | `models/champion/mae_ci/1` |
| 79.9% | `results/evaluation/final_test.json` | `models/champion/coverage` |
| 74.5% | `results/evaluation/final_test.json` | `models/champion/coverage_ci/0` |
| 86.0% | `results/evaluation/final_test.json` | `models/champion/coverage_ci/1` |
| 25.57 | `results/evaluation/final_test.json` | `models/champion/mean_width_min` |
| 4.4% | `results/evaluation/final_test.json` | `models/champion/underestimation_rate` |
| 8.18 | `results/evaluation/final_test.json` | `models/v2_as_shipped/mae` |
| 7.54 | `results/evaluation/final_test.json` | `models/v2_as_shipped/mae_ci/0` |
| 8.88 | `results/evaluation/final_test.json` | `models/v2_as_shipped/mae_ci/1` |
| 94.3% | `results/evaluation/final_test.json` | `models/v2_as_shipped/coverage` |
| 90.5% | `results/evaluation/final_test.json` | `models/v2_as_shipped/coverage_ci/0` |
| 98.1% | `results/evaluation/final_test.json` | `models/v2_as_shipped/coverage_ci/1` |
| 37.78 | `results/evaluation/final_test.json` | `models/v2_as_shipped/mean_width_min` |
| 3.1% | `results/evaluation/final_test.json` | `models/v2_as_shipped/underestimation_rate` |
| 7.03 | `results/evaluation/final_test.json` | `models/hgb/mae` |
| 6.19 | `results/evaluation/final_test.json` | `models/hgb/mae_ci/0` |
| 7.82 | `results/evaluation/final_test.json` | `models/hgb/mae_ci/1` |
| 7.82 | `results/evaluation/final_test.json` | `slices/department/0/mae` |
| 8.8% | `results/evaluation/final_test.json` | `models/hgb/underestimation_rate` |
| 8.34 | `results/evaluation/final_test.json` | `models/rf/mae` |
| 7.06 | `results/evaluation/final_test.json` | `models/rf/mae_ci/0` |
| 9.46 | `results/evaluation/final_test.json` | `models/rf/mae_ci/1` |
| 8.93 | `results/evaluation/final_test.json` | `models/ridge_scaled/mae` |
| 7.30 | `results/evaluation/final_test.json` | `models/ridge_scaled/mae_ci/0` |
| 10.52 | `results/evaluation/final_test.json` | `models/ridge_scaled/mae_ci/1` |
| 25.45 | `results/evaluation/final_test.json` | `models/prev_month_wing_mean/mae` |
| 23.41 | `results/evaluation/final_test.json` | `models/prev_month_wing_mean/mae_ci/0` |
| 27.38 | `results/evaluation/final_test.json` | `models/prev_month_wing_mean/mae_ci/1` |
| 39.76 | `results/evaluation/final_test.json` | `models/train_median/mae` |
| 35.34 | `results/evaluation/final_test.json` | `models/train_median/mae_ci/0` |
| 43.10 | `results/evaluation/final_test.json` | `models/train_median/mae_ci/1` |
| +0.64 | `results/evaluation/final_test.json` | `verdicts/champion_vs_hgb/delta` |
| -0.49 | `results/evaluation/final_test.json` | `verdicts/champion_vs_hgb/ci_low` |
| +1.75 | `results/evaluation/final_test.json` | `verdicts/champion_vs_hgb/ci_high` |
| -0.66 | `results/evaluation/final_test.json` | `verdicts/champion_vs_rf/delta` |
| -1.81 | `results/evaluation/final_test.json` | `verdicts/champion_vs_rf/ci_low` |
| +0.57 | `results/evaluation/final_test.json` | `verdicts/champion_vs_rf/ci_high` |
| +0.57 | `results/evaluation/final_test_synthetic.json` | `verdicts/champion_vs_hgb/ci_high` |
| -1.26 | `results/evaluation/final_test.json` | `verdicts/champion_vs_ridge_scaled/delta` |
| -2.80 | `results/evaluation/final_test.json` | `verdicts/champion_vs_ridge_scaled/ci_low` |
| +0.29 | `results/evaluation/final_test.json` | `verdicts/champion_vs_ridge_scaled/ci_high` |
| -17.77 | `results/evaluation/final_test.json` | `verdicts/champion_vs_prev_month_wing_mean/delta` |
| -19.43 | `results/evaluation/final_test.json` | `verdicts/champion_vs_prev_month_wing_mean/ci_low` |
| -16.05 | `results/evaluation/final_test.json` | `verdicts/champion_vs_prev_month_wing_mean/ci_high` |
| -32.09 | `results/evaluation/final_test.json` | `verdicts/champion_vs_train_median/delta` |
| -35.28 | `results/evaluation/final_test.json` | `verdicts/champion_vs_train_median/ci_low` |
| -27.92 | `results/evaluation/final_test.json` | `verdicts/champion_vs_train_median/ci_high` |
| +1.15 | `results/evaluation/final_test.json` | `verdicts/v2_as_shipped_vs_hgb/delta` |
| +0.10 | `results/evaluation/final_test.json` | `verdicts/v2_as_shipped_vs_hgb/ci_low` |
| +2.26 | `results/evaluation/final_test.json` | `verdicts/v2_as_shipped_vs_hgb/ci_high` |
| 1.12 | `results/evaluation/final_test.json` | `verdicts/champion_vs_hgb/ci_half_width` |
| 78.0% | `results/evaluation/selection.json` | `last_select_month_coverage` |
| 8.59 | `results/evaluation/final_test_synthetic.json` | `models/champion/mae` |
| 8.38 | `results/evaluation/final_test_synthetic.json` | `models/champion/mae_ci/0` |
| 8.82 | `results/evaluation/final_test_synthetic.json` | `models/champion/mae_ci/1` |
| 80.2% | `results/evaluation/final_test_synthetic.json` | `models/champion/coverage` |
| 78.6% | `results/evaluation/final_test_synthetic.json` | `models/champion/coverage_ci/0` |
| 81.8% | `results/evaluation/final_test_synthetic.json` | `models/champion/coverage_ci/1` |
| 8.92 | `results/evaluation/final_test_synthetic.json` | `models/v2_as_shipped/mae` |
| 8.73 | `results/evaluation/final_test_synthetic.json` | `models/v2_as_shipped/mae_ci/0` |
| 9.12 | `results/evaluation/final_test_synthetic.json` | `models/v2_as_shipped/mae_ci/1` |
| 79.7% | `results/evaluation/final_test_synthetic.json` | `models/v2_as_shipped/coverage` |
| 78.2% | `results/evaluation/final_test_synthetic.json` | `models/v2_as_shipped/coverage_ci/0` |
| 81.0% | `results/evaluation/final_test_synthetic.json` | `models/v2_as_shipped/coverage_ci/1` |
| 8.22 | `results/evaluation/final_test_synthetic.json` | `models/hgb/mae` |
| 7.99 | `results/evaluation/final_test_synthetic.json` | `models/hgb/mae_ci/0` |
| 8.47 | `results/evaluation/final_test_synthetic.json` | `models/hgb/mae_ci/1` |
| 7.42 | `results/evaluation/final_test_synthetic.json` | `models/ridge_scaled/mae` |
| 7.18 | `results/evaluation/final_test_synthetic.json` | `models/ridge_scaled/mae_ci/0` |
| 7.66 | `results/evaluation/final_test_synthetic.json` | `models/ridge_scaled/mae_ci/1` |
| 7.66 | `results/evaluation/final_test.json` | `slices/department/1/mae` |
| +0.37 | `results/evaluation/final_test_synthetic.json` | `verdicts/champion_vs_hgb/delta` |
| +0.20 | `results/evaluation/final_test_synthetic.json` | `verdicts/champion_vs_hgb/ci_low` |
| +1.18 | `results/evaluation/final_test_synthetic.json` | `verdicts/champion_vs_ridge_scaled/delta` |
| +0.96 | `results/evaluation/final_test_synthetic.json` | `verdicts/champion_vs_ridge_scaled/ci_low` |
| +1.39 | `results/evaluation/final_test_synthetic.json` | `verdicts/champion_vs_ridge_scaled/ci_high` |
| 5.43 | `results/evaluation/selection.json` | `per_candidate/v2_g0.05/pooled/mae` |
| 8.52 | `results/evaluation/selection.json` | `per_candidate/hgb/pooled/mae` |
| -3.09 | `results/evaluation/selection.json` | `gate/significance/delta` |
| -4.70 | `results/evaluation/selection.json` | `gate/significance/ci_low` |
| -1.69 | `results/evaluation/selection.json` | `gate/significance/ci_high` |
| -2.33 | `results/evaluation/v2_reassessment.json` | `pooled_all_months/vs_hgb/delta` |
| -3.75 | `results/evaluation/v2_reassessment.json` | `pooled_all_months/vs_hgb/ci_low` |
| -1.10 | `results/evaluation/v2_reassessment.json` | `pooled_all_months/vs_hgb/ci_high` |
| +1.02 | `results/evaluation/v2_reassessment.json` | `by_month/2026-08/vs_hgb/delta` |
| -0.09 | `results/evaluation/v2_reassessment.json` | `by_month/2026-08/vs_hgb/ci_low` |
| +2.18 | `results/evaluation/v2_reassessment.json` | `by_month/2026-08/vs_hgb/ci_high` |
| 63.1% | `results/evaluation/v2_reassessment.json` | `by_month/2026-07/coverage/coverage` |
| 55.4% | `results/evaluation/v2_reassessment.json` | `by_month/2026-07/coverage/ci_low` |
| 70.3% | `results/evaluation/v2_reassessment.json` | `by_month/2026-07/coverage/ci_high` |
| 93.7% | `results/evaluation/v2_reassessment.json` | `by_month/2026-08/coverage/coverage` |
| 90.0% | `results/evaluation/v2_reassessment.json` | `by_month/2026-08/coverage/ci_low` |
| 97.6% | `results/evaluation/v2_reassessment.json` | `by_month/2026-08/coverage/ci_high` |
| 6.67 | `results/evaluation/final_test.json` | `slices/wing/0/mae` |
| 84.4% | `results/evaluation/final_test.json` | `slices/wing/0/coverage` |
| 12.14 | `results/evaluation/final_test.json` | `slices/wing/1/mae` |
| 57.1% | `results/evaluation/final_test.json` | `slices/wing/1/coverage` |
| 6.75 | `results/evaluation/final_test.json` | `slices/wing/2/mae` |
| 84.9% | `results/evaluation/final_test.json` | `slices/wing/2/coverage` |
| 76.9% | `results/evaluation/final_test.json` | `slices/department/0/coverage` |
| 77.3% | `results/evaluation/final_test.json` | `slices/department/1/coverage` |
| 7.62 | `results/evaluation/final_test.json` | `slices/department/2/mae` |
| 84.5% | `results/evaluation/final_test.json` | `slices/department/2/coverage` |
| 73.8% | `results/evaluation/final_test_synthetic.json` | `slices/department/2/coverage` |
| 76.2% | `results/evaluation/final_test_synthetic.json` | `slices/wing/0/coverage` |
| 5.42 | `results/evaluation/selection.json` | `per_candidate/refit_g0/pooled/mae` |
| 5.38 | `results/evaluation/selection.json` | `per_candidate/v2_g0/pooled/mae` |

## V4 update (2026-11-28)

**Scope.** The statement at the top of this card, that all data is synthetic, describes the V3 model and its labelled rows. The V4 final reads also use real public data: the CDC National Hospital Ambulatory Medical Care Survey (NHAMCS), which describes visits to US emergency departments. Real and synthetic results are reported separately and never pooled. The plain-language summary is in `docs/V4_FINAL_RESULTS.md`, and every V4 number is there, with its source file. This section gives no numbers and points to that file for them.

### What changed in V4

These are candidate designs. None of them is the deployed model.

- Calibration of the range on the log scale, per triage group for NHAMCS and per department and wing for the synthetic data. A group with fewer than one hundred calibration scores uses the pooled margin.
- Cross-conformal calibration: the calibration scores come from an inner grouped split over all training hospitals, rather than from one fixed hold-out of hospitals (protocol Amendment V4-1).
- A bounded adaptive step: the update that widens or narrows the range keeps its step inside fixed bounds, and the number of times a bound is reached is logged.
- Per-unit offsets: a shift on the log scale for each hospital (NHAMCS) or site (synthetic data), shrunk toward zero for units with few outcomes. No cap is pre-registered. Offsets need the outcomes of the same unit.
- Exceedance probabilities for waits over 60 and over 120 minutes, with 200 minutes reported as an extra threshold, and a long-wait warning level set in `config/v4/serving.yaml`.
- Monitoring, canary and rollback: the serving code can run a challenger as a canary or in shadow mode, with settings taken from the environment (`app/api/main.py`). The automatic switch-off of the canary runs only when its coverage alert fires (`OPD_AUTO_ROLLBACK`), and it never swaps the model. Monitoring code is in `src/opd/serving/live_monitor.py`.

### Planned modifications, validation method and impact assessment

- **Planned modification:** a V4 retrain on the V4 calibration and offset design. Any other candidate, or any change to the thresholds, needs a new pre-registered development-and-final cycle on new data (protocol Amendment V4-2 (i)).
- **Validation method:** hospital-grouped cross-validation on the development year; a single final read of each sealed year and of the synthetic months; hospital-cluster and day-block bootstraps; the verdict rules of protocol sections 5 to 7. The acceptance criteria are the calibration criteria of the protocol. They are not redefined after a run.
- **Impact assessment:** on real US emergency-department data, the V4 candidates showed no gain in average error over the baseline, and their calibration results varied by year. Waits over 200 minutes were almost never inside the range. Per-hospital offsets helped only with outcome feedback, and the probabilities of long waits were weak. On synthetic data the queue-aware candidates were far more accurate than the baseline; that result does not transfer to any real clinic. The residual risks are in `docs/RISK_REGISTER.md`, rows 11 to 18.

### Deployment reading

- The deployed champion is still the V3 model. The V4 pieces exist in the code and are switched on by settings (for example a challenger directory for canary or shadow mode); the V4 constants are in `config/v4/`. A V4 retrain is required before any V4 output reaches a user.
- What must be monitored after any V4 deployment:
  - coverage of the range per group (triage group for NHAMCS, department and wing for the synthetic data), not only overall coverage;
  - coverage of waits over 120 minutes and of waits over 200 minutes, reported separately;
  - the size of each unit's offset, since offsets have no cap;
  - the rate at which each unit returns outcomes, since offsets give no gain without them.
- The range and the warning remain advisory. The intended use in section 2 is unchanged by V4.
