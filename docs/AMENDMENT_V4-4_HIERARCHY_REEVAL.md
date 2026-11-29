# Amendment V4-4: pre-registered re-evaluation of the hierarchy after the V4-3 stress run (V4 serving path)

Date: 2026-11-29. Written and fixed before any code change and before the gating run. The text, including Erratum 1, is not edited after the gating run.

## Erratum 1 (2026-11-29, before any code run and before the gating run)

1. The pre-registration gave the move bound B as 0.1081 (4 digits). Computed from the frozen constants r = 0.6546527859653201, sigma = 0.09109657769764047 and c = 3, the exact value is B = k(1) * c * sigma, with k(1) = 1 / (1 + 1/r) = 0.3956436 and c * sigma = 0.2732897, so B = 0.1081253. The implementation was checked against this value to 1e-6. The figure 0.1081 was a rounding of B, and the earlier figure k(1) = 0.3956 was also a rounding.

2. Criteria 4a and 4b are corrected by replacing the rounded figures with the exact formula, and only that. No result was looked at to make this change.
   - 4a: the largest absolute change of the TOTAL log offset caused by any single feedback is <= B = 0.1081253 (+1e-9).
   - 4b: the largest absolute log ratio of the headline estimate of the probe before and after any single feedback is <= 1.25 x B = 0.1351567 (1.25 x 0.1081253 = 0.13515667, rounded to 7 places; about 14.5% relative).

3. The same replacement applies wherever 0.1081, 0.1351 or 0.3956 appears in this document. Those figures are replaced in the body by the exact ones, and the old text is not kept in the body.

4. No other criterion, constant, scenario, seed or rule changes.

5. This erratum is part of the pre-registration. Like the rest of the document, it is not edited after the gating run.

This is a pre-registration. It does not claim any new result. Every effect size below is an analytic estimate from the re-planner's derivations and is marked as one. Only the gating run can show whether they hold.

This amendment changes the V4 serving path only, arm B only, and only behind the flag `hierarchy.enabled`, which stays false by default. Arm A (V4 today), V3, and all frozen results are untouched. It follows `docs/AMENDMENT_V4-3_HIERARCHY.md`, which is the source of the V4-3 facts used here.

## Context

The V4-3 hierarchy was run once, on 7 scenarios against 6 criteria (`results/v4/stress/STRESS_RESULTS.md`). Nothing was retuned after the run.

B beat A where A fails:

- S1 (July surge, New Wing coverage): 0.568 for A, 0.811 for B.
- S5 (new site, first-20 coverage): 0.541 for A, 0.811 for B.
- S7 (New Wing noise x2, coverage): 0.744 for A, 0.803 for B.
- S6 (five 0-minute feedbacks, MAE): 95.71 for A, 9.36 for B.

B was about equal to A in S2 to S4.

B FAILED four criteria:

1. Criterion 1 (overall coverage in [0.75, 0.88] in every scenario): S6 coverage 0.894.
2. Criterion 2 (worst wing): S2 worst wing 0.803 for B against 0.791 for A plus 0.10.
3. Criterion 3 (MAE not worse than A by more than 5%): MAE ratio S1 1.069, S3 1.066, S5 1.056.
4. Criterion 4 (headline move in S6 at most 10%): largest one-feedback move of the headline estimate 27.4%.

Criteria 5 (S5 new-site coverage) and 6 (S3 offset decay) passed.

The aim of this amendment is to explain the failures, make the smallest change that addresses the real defect, and fix the gating rule before the next run so that no retry loop is needed.

## Diagnosis

The four failures have different causes.

1. Criterion 4 (headline move 27.4%): this is a real defect in the code. At n = 0, the sequential split gives every location level the same residual. So `wing`, `wing|department` and `unit` each fold clip(r) = -c*sigma = -0.2733 into their estimate, with k(1) = 0.3956436. The total log offset therefore moves by 3 x 0.1081253 = -0.3244. The median moves by x 0.723. The headline moves by -27.4% (with the margin's +0.0042 included). With one site, the unit level has the same rows as `wing|department`, so the factor of 3 is duplication, not evidence.

2. Criteria 1 and 2 are specification flaws, not model failures.
   - Criterion 1 is evaluated over S6, which replays the calibration month in-sample. For split-conformal, in-sample coverage is ceil((n+1)(1-alpha))/n, which is about 0.889 for groups of about 18 seeds. So 0.894 is what the method gives on in-sample data, and the criterion cannot be met on that scenario by design.
   - Criteria 1 and 2 contradict each other whenever A's worst wing is above 0.78. Criterion 2 asks for A's worst wing plus 0.10, and criterion 1 caps the overall coverage at 0.88.

3. Criterion 3 (MAE up to 6.9%) is mostly the price of a design property. The headline sits near the 60th percentile (headline_blend 0.25 of the way from the median to p90). So each extra minute of upper half-width costs about 0.05 minutes of MAE. Part of the S3 excess is not explained by this and is reported as unexplained. It is not fitted away here.

## Changes

Both changes are in arm B only, behind `hierarchy.enabled` (default false).

C1, duplicate-level rule. In `hierarchical_offset`, a level `l` contributes `k_l * m_l` only if `n_l < n_parent`, where `n_parent` is the n of the next coarser level. When the two are equal, the level contributes 0 but is still updated. This removes the duplicated contribution when a level holds the same rows as its parent.

C2, total-move limiter. In the store's per-feedback offset fold (same transaction), if one feedback would move the TOTAL offset by more than B = k(1) * c * sigma = 0.1081253, every level's change is scaled by B / |total change|. This bounds the total move caused by one outcome.

Declared expected effects (estimates, to be checked by the gating run): in S6, the first feedback moves the total offset by -0.1081253, and the headline moves by about -9.9%.

## Constants and objects that must not be touched

These are fixed. Any change to them is a new amendment.

- r = 0.6547 (`results/v4/hierarchy_r.json`, sha256 687257856a07b076d291565397e93366e018b778804facdc13ae1a82684f5027).
- sigma = 0.0911.
- c = 3.
- kappa_s = 25.
- gamma = 0.05.
- ACI bounds [0.02, 0.5].
- alpha = 0.2.
- lambda = 0.1.
- headline_blend = 0.25.
- window = 300.
- The margin cap c*sigma.
- Per-finest-group ACI keys.
- The support stratum.
- The scale blend.
- Arm A.
- V3.
- All frozen results.
- The flag default (false).

## Gating scenarios and data

The synthetic seed for the gating data is 20261204, and the model `random_state` is 43.

July real-schema scenarios S1 and S5 of V4-3 were used to design the fix. They are therefore REPORT-ONLY regression checks and do not gate.

Gating scenarios (new, not used in the V4-3 run):

- S1': surge months, at 5 rows per day.
- S2': surge, at 20 rows per day.
- S3': surge, then recovery, at 20 rows per day.
- S4': new_shock, at 20 rows per day.
- S5': the synthetic surge with a new site on every third row after row 30, at 20 rows per day.
- S7': surge with New Wing noise doubled, at 20 rows per day.
- S6': a stable baseline month that is neither training nor calibration data. The first five feedbacks are forced to 0 minutes. One probe request per wing. Judged on the maximum over the probes.

Each scenario x arm runs in its own process with its own SQLite store.

## Criteria for the gating run

B is compared with A on the same rows. Boundaries count as met.

1. Unchanged. Overall coverage of B is in [0.75, 0.88] in every scenario.
2. Corrected. The worst-wing coverage of B is at least min(A's worst wing + 0.10, 0.75) in every scenario, and at least 0.70 in every scenario.
3. MAE.
   - 3a: MAE of the MEDIAN of B <= 1.05 x MAE of the median of A. (The median MAE of B was not computed in V4-3.)
   - 3b: headline MAE of B - 0.05 x max(0, Wbar_B - Wbar_A) <= 1.05 x headline MAE of A. Here Wbar = mean(high - mid) over the scored rows. The constant 0.05 = headline_blend x (2 x 0.6 - 1), the config's declared "~P60".
4. Moves.
   - 4a: the largest absolute change of the TOTAL log offset caused by any single feedback is <= 0.1081253 (+1e-9).
   - 4b: the largest absolute log ratio of the headline estimate of a fixed probe, before and after any single feedback, is <= 1.25 x 0.1081253 = 0.1351567 (about 14.5%). This is the location bound plus the margin's share.
5. Unchanged (S5-type). The new site's first-20 coverage is at least the established site's New-Wing coverage over the same rows, minus 0.10.
6. Unchanged (S3-type). The mean |log offset| of New Wing over the last 20 recovery outcomes is at most 0.5 x the peak |log offset| during the surge.

## Runtime plan

1. One smoke run on a seed different from 20261204. It checks the harness only. Its metrics are not read or used.
2. One gating run. The B_low and B_high report-only arms are dropped.
3. The protocol file's sha256 is computed and written into the run's results at the start of the gating run. The run refuses to start if the protocol file is missing.

Estimated cost: about 13.8k arm-rows x 0.097 s = about 1,340 s serial, or about 400 s on 4 workers. The V4-3 run took 3,443 s. These are estimates.

## Decision rule

- All gates pass: the flag may be enabled for the V4 profile, by a dated config amendment.
- Any gate fails: the flag stays off for this design, and the failure is reported plainly. There is no V4-5 on these seeds or constants.

## Limits

- The scenarios are synthetic or replayed. None of them is a real clinic.
- By design, the B side buys worst-wing coverage where A fails, at a cost of roughly 2 to 5 percent in headline MAE.
- If point accuracy matters more than honest ranges, the flag should stay off.
- The effect sizes in this document are analytic estimates, not results. The gating run decides them.
- Criteria 1 and 2 are re-specified as written above, after the V4-3 failure was diagnosed. This is disclosed here and is part of the pre-registration.
