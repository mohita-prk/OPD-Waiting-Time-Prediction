# V4 retrain report (candidate directory `models/champion_v4`, NOT promoted)

Generated 2026-11-28 from measured output. Nothing was promoted: `models/active.json` does not exist and was not created; `models/champion/*` is byte-identical before and after (hashes below).

## What the data is

`data/v2/labelled.csv` is **entirely synthetic** (1,300 rows, Jan-Aug 2026; `docs/DATASHEET.md`: "Every row, in every file ... is synthetic"; generator unknown, raw files missing). Every number below is a statement about this synthetic clinic data, not about a real hospital. The only REAL data in the project is NHAMCS (US emergency departments); it was not used here, except that the frozen shrinkage factor `results/v4/shrinkage_r.json` (r = 0.6547) was estimated on NHAMCS 2019 development data and is applied to the synthetic clinic model by the V4 serving profile. No sealed NHAMCS 2020-2022 data and no `results/v4` file was touched or written.

## Command

`train.py` has no option for the model directory (it writes `registry.champion_dir` / `challenger_dir` from `config/model.yaml`, i.e. `models/champion`), and `--out` only moves the report files. `train.py` was therefore NOT edited; a small driver outside the repo (`run_train_v4.py` in the session scratchpad) imports `opd.cli.train`, replaces `load_config` by a wrapper that sets those two config keys in memory and calls `train.run` unchanged:

```
OPD_PROFILE=v4 python run_train_v4.py
  == opd.cli.train.run(out_dir=results/ops/train_v4, track=False, allow_unvalidated_bootstrap=False)
     with cfg["registry"]["champion_dir"]="models/champion_v4", ["challenger_dir"]="models/challenger_v4"
```

`track=False` is what `--no-tracking` does: no MLflow store, no registry alias (the default tracking would have written `artifacts/mlflow/mlflow.db` and moved the `champion` registry alias). `--allow-unvalidated-bootstrap` was NOT needed: the gate passed.

Paths written (all new): `models/champion_v4/*`, `models/challenger_v4/*`, `results/ops/train_v4/{train_report.json,train_backtest_windows.csv}`. Read: `data/v2/labelled.csv`, `config/*.yaml`, `config/v4/*.yaml`.

## Training result

- Data: `data/v2/labelled.csv` (sha256 of the frame `49acea51...`, same as the V3 champion's `data_sha256`); train rows 1,141 (months 1-7), calibration/held-out rows 159 (month 8).
- `train.py` always runs its built-in 2x2 grid (`model.grid`) on windows up to June. It picked learning_rate 0.05, max_leaf_nodes 4, the same as the deployed V3 manifest (4 leaves, 20 min samples, 200 iter, lr 0.05, l2 1.0). Calendar features: OFF (stable-window MAE 4.197 with vs 4.223 without; 1% rule not met). Seed 42. No value was chosen by hand.
- Gate: PASS (hybrid MAE 6.29 vs hgb comparator 8.52, CI of the difference [-2.98, -1.54] min, BETTER; no wing/department regression).
- Because the training is deterministic, `model.joblib`, `fallback.joblib` and `calibration_set.csv` are **byte-identical** to the live V3 champion's. What V4 adds is `exceedance.joblib`, `calibration_fallback.csv` and the manifest fields.

## Manifest summary (`models/champion_v4/manifest.json`)

version `3.0.0` (the package version; same string as V3 - V4 serving state is keyed by it, so never share one database between the two), kind `hybrid`, gate_passed `true`, created_at 2026-11-28T13:05:29Z, exceedance `exceedance.joblib`, fallback_calibration `calibration_fallback.csv`, sklearn 1.9.1.

| file | sha256 |
|---|---|
| model.joblib | 9e51bbd570cff1f6d7cca61091c21292085c1395d96de4f9a71b4f3425daaada (= V3) |
| fallback.joblib | 5b9c40eede9a19b5db9f86b22bea0d6c2942ec725bbe9ee9eeee51f3c9fd94d0 (= V3) |
| calibration_set.csv | 3ba6d8993997f5c29a419a2780e95a19cab7b83ce78d8692aafcc6a073a52f6a (= V3) |
| calibration_fallback.csv | 9f843178f74b345170416d16c4f18cae3119eb421e4d78b036e47b3c3a5043fc |
| exceedance.joblib | b122293a9ad46c38375d2d4aa2a1d08ef91081f98369d0820c2d6f3c1a085767 |
| manifest.json | b8db8f793006bdbe99cac8c7d4da76ae073935333721c3bdff51b30440ca5d91 |

`models/challenger_v4/` (plain quantile GBM, written by `train.py` as a by-product, not validated here): model.joblib 3aa1d237..., calibration_set.csv d4da153a..., manifest.json 2eea0ec3....

`models/champion/*` before and after (identical):
3ba6d899...2f6a calibration_set.csv; 5b9c40ee...94d0 fallback.joblib; 184c9319...aeab0 manifest.json; 9e51bbd5...daaada model.joblib.
Evaluation ledger: `tree_sha256()` 73ca2e11...4e85 before and after; ledger file sha256 e4502da0...1299 before and after (no event appended).

## Validation

**(a) Directory.** Manifest loads; model, fallback, calibration and exceedance hashes verify (`load_model_dir`, `load_fallback`, `load_exceedance`). Exceedance thresholds 60 and 120 min, both heads `calibrated` (fitting-row base rates: P(>60)=0.72, P(>120)=0.053). `calibration_fallback.csv` (159 rows) HAS the `department` column. **`calibration_set.csv` does NOT have a `department` column** (columns: record_id, wing, actual, p10, p50, p90): `train.py` (frozen) writes the hybrid's calibration set without it. Consequence: the hybrid's calibration seed feeds the pooled level only; the (department|wing) groups start empty. With month-8 group sizes of 3 to 41 (all below `min_group_n` 100) every group would use the pooled margin anyway, so no response differs today, but the seeding of groups for the hybrid is not what the V4 design describes.

**(b) V4 pipeline** (V4 profile, temporary SQLite store, `results/v4/shrinkage_r.json` wired: r = 0.6547, status `ready`), 159 month-8 rows (the first 20 are a subset), all checks over all 159 responses:
- exceedance present on 159/159 (`gt_60`, `gt_120`, non-increasing); `exceedance_unavailable` 0; `offsets_disabled` 0; `unvalidated_model` 0 (gate_passed true); disclaimer present 159/159; low <= estimate <= high and low <= median <= high on 159/159.
- `cold_start_unit` on 159/159 in both the static run and the feedback replay: every request used the pooled margin because no group ever reached 100 scores (largest group: 41). This is the designed behaviour for groups below `min_group_n`, but it means the warning is always on for this clinic.
- `long_wait_likely` on 65/159 (static). No `wide_range`, no `stale_model`.
- Three full responses were printed in the run (hold-out rows 0, 10, 19): e.g. row 0: actual 95, estimate 88.3, range 76.7-94.8, median 86.2, exceedance {gt_60 1.0, gt_120 0.0476}, warnings [calibration_path:pooled, cold_start_unit], disclaimer "Estimate, not a guarantee. Urgent cases are seen first, so your wait can be longer."; row 10: actual 131, estimate 153.8, range 131.9-186.3, exceedance {1.0, 0.9474}, warnings add long_wait_likely.

**(c) Non-regression, same 159 rows (last labelled month = month 8), in time order.** Caveat: month 8 is also the **calibration fold** of both models (their `calibration_set.csv` is built from it), so the static coverage is in-sample for the conformal margin and is not an honest out-of-sample coverage; it is also the V3 "final test month" of the earlier protocol. Both models share this, so the comparison is fair, but it is not an independent test. Synthetic data.

| arm | MAE of estimate (min) | MAE of median | 80% range coverage | mean width (min) | told >15 min too short |
|---|---|---|---|---|---|
| V3 champion, V3 profile, static | 9.19 | 8.15 | 81.1% | 26.5 | 14.5% |
| V4 model, V4 profile, static (no feedback) | 9.25 | 8.15 | 81.1% | 27.3 | 13.8% |
| V4 model, V4 profile, feedback replay | 6.35 | 5.29 | 81.1% | 21.7 | 0.6% |

First half / second half of the month for the replay: MAE 6.54 / 6.17, coverage 82.3% / 80.0%. Reading: V4 static is the same model with a slightly wider log-scale range (+0.9 min) and a headline MAE 0.06 min worse (median MAE identical, as the model files are identical); the replay shows the online corrections (per-wing bias, bounded ACI, unit offsets) lowering MAE and width at the same coverage. The replay's pooled ACI level moved between 0.16 and 0.36 (ended 0.29; 30 misses of 159); the unit offsets stayed tiny (|log offset| <= 0.04 after shrinkage), so most of the replay gain probably comes from the per-wing bias correction that V3 also has (a V3-with-feedback arm was not run, so this is not isolated). Nothing was tuned.

**(d) Degraded mode** (temporary copy of `models/champion_v4` with `model.joblib` overwritten by junk, V4 profile): pipeline status `degraded` (load error: hash mismatch), all 159 responses `model_kind glm_fallback`, `calibration_path:fallback` on 159/159, no `fallback_uncalibrated`, range calibrated on the GLM's own `calibration_fallback.csv` (159 seed scores, with department groups), no hybrid margin; exceedance still served; no drivers (the GLM has none). Accuracy on the same rows: MAE 12.28, coverage 81.1%, width 32.9. Variant with `calibration_fallback.csv` also removed: path `fallback_uncalibrated`, warning `fallback_uncalibrated`, coverage 72.3%, width 28.2 (the GLM's raw range, no hybrid margin).

**(e) Tests and lint:** `pytest tests/api tests/serving tests/registry tests/models tests/calibration` - 425 tests collected, run exited 0 with all dots (no failure, no skip marker; 2 library deprecation warnings), no test file changed; `ruff check src app tests`: All checks passed.

## Activate / roll back (NOT run)

Activate (writes `models/active.json` and `results/ops/rollback_log.jsonl`; the target is loaded and hash-checked first; the old active becomes `previous`; the API follows the pointer within about 5 seconds):

    python -m opd.cli.rollback --to models/champion_v4 --reason "promote V4"

Because the V3 and V4 manifests both say version 3.0.0, V4 scores/ACI/offsets would be stored under the same version key as any earlier V3-profile state in the same database; use a fresh database (or bump the version) before activating. The API must also run with OPD_PROFILE=v4 for exceedance, typed warnings and the offsets to appear (with the V3 profile it would serve exactly like V3).
Roll back: `python -m opd.cli.rollback --to previous` (pointer swap back; with no pointer file the API loads `serving.model_dir` = `models/champion`, which was never modified).

## Open issues

1. `train.py` cannot be pointed at another model directory without a config change; a driver that overrides two config keys in memory was used. A `--model-dir` option (or a V4 `registry` key) would remove the need.
2. `calibration_set.csv` lacks `department` (see (a)); only the fallback calibration has it.
3. The trained model is identical to V3's; V4 gains come from the serving layer (log-scale Mondrian margin, ACI, unit offsets, exceedance, typed warnings), not from a new fit. The comparison month is the calibration month, so it is not an independent test; synthetic data only.
4. `cold_start_unit` fires on every request for this clinic data (no group reaches 100 scores).
5. The frozen r = 0.6547 comes from NHAMCS (real US ED data) and is applied to a synthetic clinic; its transfer is untested.
6. Same version string 3.0.0 for V3 and V4 models (see above).
7. `train.py` re-runs its grid; it chose the deployed values, but it is a tuning step, so "no tuning" holds only in the sense that nothing was chosen by hand.
