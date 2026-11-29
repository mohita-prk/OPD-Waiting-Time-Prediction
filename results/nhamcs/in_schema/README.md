# NHAMCS 2019 in the OPD schema: results

Generated from the JSON files in this folder by `opd.cli.nhamcs_in_schema`; do not edit by hand.

**REAL US emergency-department waits; five input columns, department and wing are SYNTHETIC/proxy.** Nothing here describes an Indian outpatient clinic or the accuracy of a real hospital.

## Leakage checks

- generator signature accepts the target: **False**
- generator rejects a frame that holds the wait column: **True**
- shuffling the wait across rows (3 times) leaves the generated columns bit-identical: **True**

Spearman correlation with the wait, hospital-block bootstrap 95% CI, and what other generator seeds give:

| synthetic column | Spearman | 95% CI | via real covariates | remainder | other seeds mean (2.5%..97.5%) | this seed inside |
|---|---|---|---|---|---|---|
| patients_ahead | +0.035 | [-0.016, +0.082] | +0.040 | +0.021 | +0.013 (-0.032..+0.060) | True |
| doctors_on_duty | +0.044 | [-0.030, +0.115] | +0.063 | +0.023 | +0.008 (-0.069..+0.077) | True |
| avg_consult_min | -0.017 | [-0.052, +0.019] | -0.051 | +0.003 | -0.021 (-0.057..+0.014) | True |
| lab_tests_pending | -0.023 | [-0.061, +0.011] | -0.071 | +0.016 | -0.042 (-0.070..-0.013) | True |
| distance_km | +0.003 | [-0.040, +0.045] | +0.016 | +0.010 | -0.013 (-0.053..+0.024) | True |

Reference: the REAL arrival_hour has Spearman +0.045 (95% CI [+0.021, +0.069]).

A correlation of a synthetic column with the wait can only come from (1) the real covariates it is built from ('via_real_covariates_spearman': the fit of the column on those covariates, no hospital id, no wait), or (2) chance in the per-hospital random draws ('other_seeds': regenerating with other seeds shows how large that chance part is). The wait is never an input.

## Validation (`validate_frame`)

- rows: 16369; waits above 200 min: 509; above 600 min: 52; equal to 0: 717; max 1440
- default check: 1 issue(s): wait_min: out_of_range - outside [0.5, 600] (769 rows)
- with the data set's own wait range [0, 1440]: valid = **True**
- src/opd/data/schema.py is unchanged (HARD_RANGES wait = 0.5-600). This data set uses its own wait range [0, 1440] through opd.data.nhamcs_schema.validate_in_schema; zero-minute waits are real and kept.

## Cleaning

- the typo rule (wait > 200 divided by 10) would wrongly change **509** real waits (3.1% of rows)
- wait mean 39.2 -> 29.4, p99 343 -> 174, max 1440 -> 200
- used: labelled=False (no target-typo rule); waits unchanged: True; steps: {'rows_before': 16369, 'rows_after': 16369, 'units': 0, 'sentinels': 0, 'stuck': 0, 'duplicates': 0}

## End to end (HybridModel -> model directory -> ServingPipeline, temporary SQLite store)

- hospitals train/calibration/test: {'train': 117, 'calibration': 39, 'test': 39}; rows: {'train': 10341, 'calibration': 2974, 'test': 3054}; pipeline status: ready; model files: calibration_set.csv, fallback.joblib, manifest.json, model.joblib

| record | actual wait | estimate | range | median | warnings |
|---|---|---|---|---|---|
| N002050 | 1 | 45.4 | 4-121.9 | 19.9 | none |
| N006392 | 4 | 20.6 | 4-51.9 | 10.1 | none |
| N000531 | 119 | 50.3 | 7.8-130.7 | 23.5 | none |
| N009212 | 27 | 32.3 | 5.2-84.1 | 15 | none |
| N011939 | 1 | 33.2 | 6.3-87.3 | 15.1 | none |

The wiring works end to end on real waits. The five rows are a demonstration, not an evaluation: the model sees synthetic inputs, so these numbers say nothing about a real hospital.

## Control experiment (hospital-grouped CV) - a control, not a final test

16369 visits, 195 hospitals, 5 folds (GroupKFold, seed 20261128); 10000 hospital-block bootstrap resamples. docs/EVALUATION_PROTOCOL.md 2.3: BETTER if CI upper < 0 and relative improvement >= 5%; WORSE if CI lower > 0; otherwise NO DETECTABLE DIFFERENCE.

| model | inputs | MAE (min) | pinball | 80% coverage |
|---|---|---|---|---|
| median | baseline | 33.02 [28.92, 37.48] | 12.30 [10.80, 13.93] | 0.82 |
| ridge | real_only | 33.02 [29.00, 37.34] | 12.32 [10.85, 13.94] | 0.79 |
| ridge | real_plus_synthetic | 33.09 [29.08, 37.42] | 12.34 [10.88, 13.97] | 0.78 |
| hgb | real_only | 33.23 [29.24, 37.49] | 12.32 [10.84, 13.92] | 0.76 |
| hgb | real_plus_synthetic | 33.22 [29.21, 37.55] | 12.35 [10.85, 14.00] | 0.77 |
| hybrid | real_only | 33.09 [29.05, 37.46] | 12.23 [10.78, 13.83] | 0.79 |
| hybrid | real_plus_synthetic | 33.30 [29.27, 37.66] | 12.33 [10.86, 13.94] | 0.77 |

Adding the synthetic columns (real+synthetic minus real-only; negative = better):

| model | metric | delta | 95% CI | relative improvement | verdict |
|---|---|---|---|---|---|
| ridge | mae | +0.073 | [+0.004, +0.143] | -0.2% | WORSE |
| ridge | pinball | +0.024 | [-0.014, +0.064] | -0.2% | NO DETECTABLE DIFFERENCE |
| hgb | mae | -0.006 | [-0.213, +0.174] | +0.0% | NO DETECTABLE DIFFERENCE |
| hgb | pinball | +0.038 | [-0.044, +0.128] | -0.3% | NO DETECTABLE DIFFERENCE |
| hybrid | mae | +0.211 | [+0.106, +0.322] | -0.6% | WORSE |
| hybrid | pinball | +0.095 | [+0.043, +0.150] | -0.8% | WORSE |

Each variant against the global-median baseline (negative = better than the median):

| variant | metric | delta | 95% CI | verdict |
|---|---|---|---|---|
| ridge / real_only | mae | -0.004 | [-0.396, +0.389] | NO DETECTABLE DIFFERENCE |
| ridge / real_only | pinball | +0.022 | [-0.195, +0.246] | NO DETECTABLE DIFFERENCE |
| ridge / real_plus_synthetic | mae | +0.069 | [-0.334, +0.473] | NO DETECTABLE DIFFERENCE |
| ridge / real_plus_synthetic | pinball | +0.046 | [-0.175, +0.279] | NO DETECTABLE DIFFERENCE |
| hgb / real_only | mae | +0.206 | [-0.254, +0.688] | NO DETECTABLE DIFFERENCE |
| hgb / real_only | pinball | +0.019 | [-0.188, +0.221] | NO DETECTABLE DIFFERENCE |
| hgb / real_plus_synthetic | mae | +0.200 | [-0.173, +0.598] | NO DETECTABLE DIFFERENCE |
| hgb / real_plus_synthetic | pinball | +0.057 | [-0.124, +0.237] | NO DETECTABLE DIFFERENCE |
| hybrid / real_only | mae | +0.073 | [-0.215, +0.372] | NO DETECTABLE DIFFERENCE |
| hybrid / real_only | pinball | -0.064 | [-0.236, +0.104] | NO DETECTABLE DIFFERENCE |
| hybrid / real_plus_synthetic | mae | +0.284 | [-0.051, +0.628] | NO DETECTABLE DIFFERENCE |
| hybrid / real_plus_synthetic | pinball | +0.031 | [-0.132, +0.197] | NO DETECTABLE DIFFERENCE |

- ridge mae: adding the synthetic columns -> WORSE (delta +0.073, 95% CI [+0.004, +0.143]); differences smaller than 0.070 cannot be detected
- ridge pinball: adding the synthetic columns -> NO DETECTABLE DIFFERENCE (delta +0.024, 95% CI [-0.014, +0.064]); differences smaller than 0.039 cannot be detected
- hgb mae: adding the synthetic columns -> NO DETECTABLE DIFFERENCE (delta -0.006, 95% CI [-0.213, +0.174]); differences smaller than 0.193 cannot be detected
- hgb pinball: adding the synthetic columns -> NO DETECTABLE DIFFERENCE (delta +0.038, 95% CI [-0.044, +0.128]); differences smaller than 0.086 cannot be detected
- hybrid mae: adding the synthetic columns -> WORSE (delta +0.211, 95% CI [+0.106, +0.322]); differences smaller than 0.108 cannot be detected
- hybrid pinball: adding the synthetic columns -> WORSE (delta +0.095, 95% CI [+0.043, +0.150]); differences smaller than 0.054 cannot be detected

Pre-registration found: True; sha256 of its text: `c0788b1f662b1e7006a7b03789eea0e9983c529f8298b11e1cbe2d12cbd2a51f`.
