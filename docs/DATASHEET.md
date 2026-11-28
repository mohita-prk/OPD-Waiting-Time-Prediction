# Datasheet: OPD Pulse waiting-time data

Follows the question groups of Gebru et al., "Datasheets for Datasets". Counts are copied from `data/v2/prepare_report.json` and `results/eda/eda.json`.

**Synthetic data.** Synthetic data is all there is here. Every row, in every file described below, is synthetic. No real patient, hospital or clinician is behind any row, and nothing computed on it says anything about a real hospital.

## 1. Motivation

- Purpose: to train and test a waiting-time estimator for a demo outpatient department (OPD) and to exercise the data-quality, evaluation, serving and monitoring code around it.
- Who made it: the original rows came with the project from earlier work (earlier reports are in `docs/legacy_v1_reports`). The v3 revision cleaned and re-documented them. Who generated the original rows and how is not recorded.
- Funding: none recorded.

## 2. Composition

| Set | File | Rows | Labelled | Dates |
|---|---|---|---|---|
| Labelled | `data/v2/labelled.csv` | 1,300 (1,000 from the earlier `train` file, 300 from the earlier `later` file) | yes | 2026-01-01 to 2026-08-31 |
| Unlabelled hold-out | `data/v2/holdout_clean.csv` | 250 | no (no wait column) | September 2026 |
| Quarantine | `data/v2/quarantine.csv` | 2 | yes, but set aside | July 2026 |

One row is one outpatient visit. Columns of the labelled file and what each means:

| Column | Meaning | Known when the patient asks? |
|---|---|---|
| record_id | row identifier, unique; never a feature | no |
| date | visit date; used for time-ordered splits and calendar features only | yes |
| patients_ahead | people waiting ahead of the patient | yes |
| doctors_on_duty | doctors on shift | yes |
| arrival_hour | hour of arrival (0 to 23) | yes |
| avg_consult_min | typical consultation length, minutes | yes |
| lab_tests_pending | laboratory backlog | yes |
| distance_km | the patient's distance, kilometres | yes |
| department | General, Orthopaedics or Paediatrics | yes |
| wing | Old Wing, New Wing or Annexe | yes |
| wait_min | the target: the waiting time in minutes | no (arrives afterwards through `/feedback`) |
| source | which earlier file the row came from; bookkeeping, never a feature | no |

The column `wait_min_original` (the target before typo correction) exists only in the earlier cleaned files (`data/processed/`); it is derived from the target and must never be a feature. The table above follows `results/eda/eda.md`, "Which columns may be used at prediction time".

Facts about the labelled rows (`results/eda/eda.json`): no exact duplicates, record ids unique, 8 months. The months are not alike: the mean wait is 72.8 minutes in January to June and 111.23 minutes in July and August, and the queue length (patients_ahead) roughly doubles, a mean of 38.564 against 75.08. Other inputs hardly change. This shift is why a time-ordered evaluation is used (`docs/EVALUATION_PROTOCOL.md`).

Personal data: none. There are no names, phone numbers, identifiers of people, free text or dates of birth. `record_id` identifies a row, not a person. The only date is the visit date.

## 3. Collection process

- The data is Synthetic data. The generator that produced the original rows is **unknown**, and no description of how the rows were drawn exists.
- The raw files `train.csv` and `later.csv` are **not available**: `dvc status -c` reported them missing (`results/logs/dvc_second_repro_push_status.txt`; they are tracked as `data/raw/train.csv.dvc` and `data/raw/later.csv.dvc`). Only an earlier, already cleaned version of the data exists. Its missing values were filled with medians by the old pipeline (`data/v2/prepare_report.json`, `note`).
- Consequently the cleaning below could be applied only to what the earlier version left behind.

## 4. Preprocessing and cleaning (v3)

Rules are in `src/opd/data/` and are shared by training and serving. What they did on the labelled file (`data/v2/prepare_report.json`):

- Rows before and after cleaning: 1,300 and 1,300. Unit slips: 0. Sentinels: 0. Duplicates: 0.
- **108 values of `lab_tests_pending` were marked missing.** They form one block of 108 identical values equal to the column median (20); a block of that length is not a plausible run of real readings and is consistent with the earlier median imputation (`results/eda/eda.json`, `longest_run`). This is 8.3% of the column (`missing_rate`). The model sees them as missing, not as 20.
- **Two waits above 200 minutes were quarantined, not changed** (record R20005, 216 minutes, and record R20126, 207 minutes; `data/v2/quarantine.csv`). They stay in the labelled data. Whether they are typos is unknown.
- **`avg_consult_min`: 66 rows equal the column median, 12.5** (`results/eda/eda.json`, `equal_to_train_median`). Some of these are values filled in by the old median imputation. They cannot be told apart from real readings, because they do not form runs (the longest run of equal values in the column is 2). **They cannot be recovered**, and they remain in the data. How many of the 66 are imputed is not known.
- 12 rows had a wait that differs between the typo-corrected and the original version (`results/eda/eda.json`, `raw.wait_min_differs_from_original`).
- The September file had no faults found by the same rules (`holdout_cleaning`) and has no labels.

## 5. Uses

Intended: training and testing the estimator inside this repository; demonstrating evaluation, monitoring and deployment practice.

Not intended, and not supported by anything here:

- any real operational use or any decision about care;
- any claim about real hospitals, real waiting times or real people;
- any fairness claim: the data has no attributes of people;
- quoting accuracy numbers from this data as real-world performance;
- treating the first four months as a stand-in for a different year, season or hospital.

Known gaps and limits: 1,300 labelled rows over 8 months is small (single months have about 150 visits); the surge in July and August has only two months; the original generator and raw files are missing; the imputation footprints above cannot be fully undone; the New Wing and General slices of the final month hold fewer than 30 visits.

## 6. Distribution

The files live in the repository (`data/v2/`) and are tracked by DVC (`dvc.yaml`, `dvc.lock`) with a local remote. There is no public release and no licence has been chosen for the data; do not redistribute it as if it were a dataset of real visits.

## 7. Maintenance

- Owner role: data owner (see `docs/RISK_REGISTER.md`). No update schedule.
- The labelled and hold-out files are fingerprinted (SHA-256 in `data/v2/prepare_report.json`); a changed file changes the hash recorded in the model manifest.
- Months 1 to 8 have all been used by some decision (`docs/EVALUATION_PROTOCOL.md`). Real labels for September, or any later month, would give the first untouched real test.

### Retention

prediction_log kept for the demo only; no deletion job (cut: no personal data)

The API stores each prediction (inputs, estimate, range, model version, request id) in the `prediction_log` table so that staff feedback can be matched to it. Because the inputs are numbers about a queue and no field identifies a person, the project cut a retention-and-deletion job. This is an assumption about this synthetic demo: with real data, the table would hold health-related operational data and would need a retention period, a tested deletion job and a privacy review. The application log is separate: it records events, the model version and the estimate, never the request fields (`tests/api/test_logging.py`).

## 8. The separate generated SYNTHETIC set

A second data set, also Synthetic data, was generated for testing (`data/synth/`; generator `src/opd/data/synthetic.py`; settings `config/synth.yaml`; seed 20261127). It has 14,684 clean rows over one year, a raw version with seeded faults (14,728 rows), and a log of every injected fault. It exists to check the cleaning code against faults with a known answer, and to give months that no decision has read, so the method can be tested once without prior exposure. It does not replace the real rows. Months 9 to 12 contain invented regimes. It is reported separately from the labelled rows and never pooled with them (`docs/EVALUATION_PROTOCOL.md`, Amendment 1). Its own datasheet, with the validation against the labelled rows and the seeded-fault results, is `results/synthetic/DATASHEET.md`.

## V4 update (2026-11-28)

**Scope.** The statement at the top of this datasheet, "Synthetic data is all there is here", was written for the V3 labelled rows. It does not hold for V4. The V4 final reads use real public files: the CDC National Hospital Ambulatory Medical Care Survey (NHAMCS) for 2020, 2021 and 2022. These describe visits to US emergency departments and the wait recorded for each visit. The synthetic data (generated by this project's code) are still used in V4 and are reported separately.

**Use terms.** The CDC terms (`readme2019.txt`, as quoted in `docs/NHAMCS_IN_SCHEMA.md`) allow statistical reporting and analysis only. No attempt may be made to identify patients or hospitals, and the file may not be linked with identifiable data. The raw CDC archives stay outside this repository; they are found through `OPD_NHAMCS_DIR` or a `data_nhamcs` folder beside the repository. The repository keeps only the re-expressed 2019 development file (`data/nhamcs_in_schema/`).

**Sealed years.** Before the final stage, the 2020, 2021 and 2022 files were checked for schema only: column names, types and codes. No statistic of the wait was computed for them before the final stage. Each archive was parsed with `python -I` in its own empty folder outside the repository, and its SHA-256 value is recorded (`docs/EVALUATION_PROTOCOL_V4.md`, section 2).

**Per-year code mapping and hospital key.** Hospital codes are reassigned each year. Each year's codes are mapped through a per-year dictionary in `config/v4/nhamcs_years.yaml`, which was checked before any wait was read. A hospital is identified only by `year:HOSPCODE`. A bare hospital code is never used as a key, and codes are never compared across years (protocol section 2; the final result files, Notes).

**Sample design.** NHAMCS is a multistage sample: hospitals, one random four-week window per hospital, and a sample of visits. It is not a census of visits. The V4 metrics are unweighted: each visit counts once, and the survey weight is not used as a weight or as a model input (`docs/NHAMCS_IN_SCHEMA.md`; the Notes of each final result file). Confidence intervals resample whole hospitals.

**Counts used in the V4 final reads.** NHAMCS 2022: 13272 visits in 174 hospitals. NHAMCS 2021: 13870 visits in 175 hospitals. NHAMCS 2020: 12974 visits in 168 hospitals. Development: NHAMCS 2019, 16369 visits with a recorded wait in 195 hospitals. Synthetic: 2399 test rows (synth_v2 months 11-12) and 2414 rows (the old synthetic set, non-regression only).

**Permitted and excluded use.** Statistical evaluation of the method, as described in the V4 result files. Not for identifying a patient or a hospital, not for linking to identifiable data, and not as evidence of the accuracy of any clinic. NHAMCS describes US emergency departments and holds no queue information.

**Reruns.** The raw CDC files are not in this repository. A rerun of the V4 analysis needs them obtained again under the same CDC terms.
