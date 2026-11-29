# NHAMCS 2019 emergency visits in the OPD schema (datasheet and control experiment)

**What this is.** The CDC NHAMCS 2019 emergency-department file (REAL US emergency visits, 16,369 visits with a valid wait,
195 hospitals) re-expressed in this project's eight-input schema, so that the project's pipeline pieces (validation, cleaning,
the hybrid model, the model directory, the serving pipeline) can be run on **real waits** instead of only on our synthetic
data. NHAMCS records none of patients ahead, doctors on duty, consultation time, pending lab tests, distance, department or
wing. Those columns are filled **synthetically** (below) in a way that cannot see the wait.

**Honesty labels.** Waits are REAL (US emergency departments). Five input columns are SYNTHETIC. `department` and `wing` are
DERIVED proxies (our own labels, not hospital data). This is not an Indian outpatient clinic, the file is a multistage
sample (hospitals, a 4-week window per hospital, a sample of visits) and not any hospital's queue, and no score on it is the
accuracy of a real hospital.

**Use terms (CDC `readme2019.txt`).** The data may be used for statistical reporting and analysis only. No attempt may be made
to identify patients or hospitals, and the file may not be linked with identifiable data. The raw CDC files stay OUTSIDE this
repository (`opd.data.nhamcs` finds them through `OPD_NHAMCS_DIR` or `<repo parent>/data_nhamcs`); only the re-expressed
file in `data/nhamcs_in_schema/` is here. Hospital codes are the CDC's random codes and are used only to group rows.

Files: `data/nhamcs_in_schema/nhamcs_in_schema.csv` (one row per visit, `source` = `nhamcs2019_real_with_synthetic_columns`),
`data/nhamcs_in_schema/metadata.json` (every column and its kind), code `src/opd/data/nhamcs_schema.py`, command
`python -m opd.cli.nhamcs_in_schema`, settings `config/nhamcs_in_schema.yaml`, results `results/nhamcs/in_schema/`.

## 1. Columns

| column | kind | how |
|---|---|---|
| `arrival_hour` | REAL | hour (0-23) of ARRTIME |
| `wait_min` | REAL | WAITTIME: minutes from arrival to first provider contact (median 15, mean 39, p99 343, max 1440; 717 zeros) |
| `department` | DERIVED proxy | Paediatrics if age < 18; Orthopaedics if injury flag = 1 and age >= 18; otherwise General. Missing age counts as adult; a missing or "questionable" (2) injury flag counts as no injury |
| `wing` | DERIVED proxy, ARBITRARY | the 4 US census regions relabelled as 3 wings: Northeast and West -> Old Wing, Midwest -> New Wing, South -> Annexe. This is **not** a hospital wing and carries no meaning beyond "a region" |
| `patients_ahead`, `doctors_on_duty`, `avg_consult_min`, `lab_tests_pending`, `distance_km` | SYNTHETIC | drawn by `generate_synthetic_columns` (section 2) |
| `hospital`, `region`, `metro`, `month`, `weekday`, `triage`, `ambulance`, `age`, `sex`, `injury`, `weight` | REAL | kept as extra columns; `weight` (survey weight) and `hospital` are never model inputs |

Marginal ranges follow `config/synth.yaml`: patients_ahead 0-80, doctors 1-10, consult 4.0-20.0, lab 0-40, distance 0.5-40.0
(approximately uniform, exactly inside the range).

## 2. The generator, and why it cannot leak the wait

Each synthetic column is a latent score `z = sum(weight x component) + weight_noise x noise`, pushed through the normal CDF
onto its range. The components are only: real covariates (hour of day, weekday, month, metro flag, triage, age, ambulance),
**per-hospital random draws** and fresh noise.

| column | components (weights in `COEFFICIENTS`) |
|---|---|
| patients_ahead | hospital busy-ness 0.50, hour wave 0.35 (afternoon peak), weekday 0.30 (Monday busiest), metro 0.25, winter month 0.15, noise 0.80 |
| doctors_on_duty | hospital size 0.80, hour wave 0.25, noise 0.55 |
| avg_consult_min | triage acuity 0.40, age 0.30, hospital pace 0.30, noise 0.80 |
| lab_tests_pending | acuity 0.50, ambulance 0.35, age 0.30, hospital busy-ness 0.25, noise 0.70 |
| distance_km | non-metro 0.60, hospital catchment 0.30, noise 0.75 |

A hospital's busy-ness (size, pace, catchment) is one draw from `default_rng([seed, hospital_id, stream])`, fixed seed 20261128:
a function of the id number alone, independent of the data and of which other hospitals are present.

**Guarantees, each tested in `tests/nhamcs/test_in_schema.py` and recorded in `results/nhamcs/in_schema/leakage.json`:**

1. The function signature has no target parameter, and the function **refuses** a frame holding any column outside
   `ALLOWED_INPUTS` (hospital, arrival_hour, weekday, month, region, metro, triage, age, injury, ambulance). The wait, hospital
   mean wait, length of stay, boarding time, wait quantiles and the survey weight are therefore impossible to pass in.
2. Permutation test: the wait is shuffled across rows and the data set rebuilt; the generated columns (and the proxies) are
   bit-identical.
3. Spearman correlation of every synthetic column with the wait, with a hospital-block bootstrap 95% CI, plus a split of what runs
   through real covariates and what is chance in the per-hospital draws (regenerating with 200 other seeds shows the size of
   that chance part). Any correlation must be explainable by the covariates named above, never by the wait.

One reading limit: the real waits differ a lot between hospitals (about 37% of log-wait variance). Because each hospital's
random draw is independent of its waits, the correlation of a synthetic column with the wait over 195 hospitals is a chance
quantity (across 200 other seeds the 95% range is about +-0.03 to +-0.07 depending on the column); that is why the interval is a hospital-block bootstrap and why other seeds are shown.

## 3. Known issues in what is shared

* Our validation caps `wait_min` at 0.5-600 (`HARD_RANGES`). Real waits include 0 (717 rows) and reach 1440 (52 rows above 600,
  509 above 200). `src/opd/data/schema.py` is **not** changed; this data set uses its own wait range 0-1440 through
  `validate_in_schema`.
* Our cleaning divides any wait above 200 by 10 as a "typo". On real waits that would rewrite 509 true values. The cleaning here
  runs with `labelled=False`.
* `opd.data.nhamcs.load_visits` documents `injury` as "1 yes, 2 no"; the 2019 codebook and the data say 0 = no, 1 = yes,
  2 = questionable injury status. The department proxy uses the codebook meaning (1 = yes). The loader file was not edited.
* The injury flag is recoded from reason-for-visit and diagnosis codes, so it is partly known only after the visit. It is not
  derived from the wait, so it cannot leak the wait, but it is not a pure arrival-time input.
* NHAMCS has no calendar date (month and weekday only), so the hybrid model runs with its calendar features off.

## 4. Pre-registration of the control experiment

Written **before** the control experiment (and before the leakage, validation, cleaning and end-to-end steps) was run for the
first time. The text between the markers is hashed into `results/nhamcs/in_schema/control_experiment.json`.

<!-- PREREG:BEGIN -->
**Expectation: adding the synthetic columns gives no detectable gain.**

Why: the five columns are generated from real covariates (hour, weekday, month, metro, triage, age, ambulance) that the
real-only models already see, plus per-hospital random draws and noise that are independent of the waits. They contain no
information about the wait that is not already in the real columns.

Design, fixed in advance: hospital-grouped 5-fold cross-validation (GroupKFold with shuffle, seed 20261128) on the cleaned in-schema
data; models ridge (on log wait, alpha 1.0), HistGradientBoosting quantile heads, and the project's HybridModel; each with
real-only inputs and real+synthetic inputs, plus the global-median baseline. Metrics: MAE of the median prediction and mean
pinball loss over p10/p50/p90. Differences by a hospital-block bootstrap (whole hospitals resampled, 10,000 resamples, seed
20261128), verdicts exactly as in `docs/EVALUATION_PROTOCOL.md` 2.3 (BETTER: CI upper < 0 and relative gain >= 5%; WORSE: CI lower
> 0; otherwise NO DETECTABLE DIFFERENCE).

Predicted verdicts for real+synthetic versus real-only: NO DETECTABLE DIFFERENCE for every model and metric. A WORSE verdict
for a flexible model (extra noise columns) would not surprise us. **A BETTER verdict would be a red flag for leakage, not a
success**, and would trigger an audit of the generator before anything is reported as a gain.

Also predicted: models beat the global-median baseline by little at most, because per-visit real columns explain about 3% of
log-wait and the rest is hospital-level; this is context, not part of the pre-registered claim.

This is a control, not a final test. It does not estimate the accuracy of any real hospital.
<!-- PREREG:END -->

## 5. Results (run after the pre-registration above; full tables in `results/nhamcs/in_schema/README.md`)

All numbers are REAL US emergency waits with SYNTHETIC input columns; they are a control, not a final test, and not the accuracy
of any hospital.

**Leakage checks.** Signature has no target: yes. A frame holding `wait_min` is refused: yes. Shuffling the wait across rows (3
shuffles, 98% of waits moved each time) leaves the five columns and both proxies bit-identical: yes. Spearman correlation with
the wait (hospital-block bootstrap, 2,000 resamples): patients_ahead +0.035 [-0.016, +0.082], doctors_on_duty +0.044 [-0.030, +0.115],
avg_consult_min -0.017 [-0.052, +0.019], lab_tests_pending -0.023 [-0.061, +0.011], distance_km +0.003 [-0.040, +0.045]. Every interval
includes zero, and every value lies inside the range produced by 200 other generator seeds. The signs that are not zero are
explained by the real covariates the columns are built from (e.g. the real arrival hour has Spearman +0.045 with the wait and feeds
patients_ahead and doctors; triage and age feed consultation time and labs).

**Validation.** `validate_frame` with the project's range flags 769 rows (wait outside 0.5-600): 52 above 600, 717 equal to 0. With
the data set's own range 0-1440 it passes. 509 waits are above 200.

**Cleaning.** The target-typo rule would wrongly change 509 real waits (3.1%), taking the mean from 39.2 to 29.4 and the maximum from
1440 to 200. Cleaning runs with `labelled=False`; the other rules change nothing (0 unit fixes, 0 sentinels, 0 stuck runs, 0 duplicates).

**End to end.** A HybridModel fitted on 117 hospitals, calibrated on 39, written with `write_model_dir` and served by a
`ServingPipeline` on a temporary SQLite store answered 5 real held-out rows with no errors and no warnings (status `ready`). On a
single hospital-held-out split the hybrid's p50 had MAE 39.3 minutes against 39.0 for the training median (39 test hospitals; not better than the median).

**Control experiment (hospital-grouped 5-fold CV, 10,000 hospital-block bootstrap resamples).** MAE in minutes of the median
prediction: global median 33.02; ridge 33.02 real-only vs 33.09 with synthetic columns; HGB 33.23 vs 33.22; hybrid 33.09 vs 33.30.
Real+synthetic versus real-only: ridge MAE WORSE (+0.07 min, CI [+0.004, +0.143]), ridge pinball NO DETECTABLE DIFFERENCE, HGB MAE and
pinball NO DETECTABLE DIFFERENCE, hybrid MAE WORSE (+0.21, CI [+0.11, +0.32]), hybrid pinball WORSE (+0.10). No BETTER verdict anywhere.

**Reading, plainly.** The pre-registered claim (no gain from the synthetic columns) held: nothing was BETTER. Our one-line
prediction "NO DETECTABLE DIFFERENCE for every model and metric" was **partly wrong**: three of six comparisons came out WORSE by the
protocol's rule (ridge MAE, hybrid MAE, hybrid pinball), by 0.2% to 0.8% (0.07 to 0.21 minutes). The pre-registration allowed WORSE
for flexible models; the ridge result was not anticipated, but the size (0.07 minutes) is practically nil. The synthetic columns are noise
for the models, as intended. No model, with or without them, is detectably better than the global median (all differences
vs the median: NO DETECTABLE DIFFERENCE, CIs about +-0.4 minutes). That agrees with the measured fact that per-visit real columns explain
about 3% of log-wait and that most of what is predictable lies between hospitals, which a hospital-grouped split cannot use.
