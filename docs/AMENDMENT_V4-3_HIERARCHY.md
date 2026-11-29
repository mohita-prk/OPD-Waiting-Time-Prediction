# Amendment V4-3: hierarchical shrinkage with backoff, bounded feedback, and stress test (V4 serving path)

Date: 2026-11-29. Written before any evaluation run; the protocol text is fixed once the stress run is executed.

This amendment changes the V4 serving path only. It is motivated by a failure in the July replay and is disclosed as such. It does not change any pass mark, any frozen result, or the V3 path.

## Context

In the July replay (`results/e2e/replay.csv`, 141 requests, V3 path), New Wing went wrong:

- Error: MAE 14.6 for New Wing against about 6 for the other wings.
- Range coverage: 54% for New Wing against 86-87% for the other wings.
- Worst errors: 30-60 min, all in New Wing.

From the generator (`config/synth.yaml`, regime `surge`), July changed in four ways at once:

| Change in July | From | To |
|---|---|---|
| New Wing level | - | +31 min |
| Queue slope (all wings) | 0.743 | 1.075 min/patient |
| Queue range | 0-80 | 35-113 (outside training) |
| New Wing noise sd | 5.3 | 8.0 |

Later regimes add a shift that reverses (`recovery`: New Wing +14) and a shock in a different dimension (`new_shock`: Paediatrics +14 in every wing).

The aim is to understand the failures as general patterns, not as a New Wing patch; to handle unseen cases; to make the smallest change that does this; and to fix the plan so that it does not need test-and-retry loops.

## Failure patterns

| # | Pattern | Mechanism (code) | Evidence | Fix pattern |
|---|---|---|---|---|
| F1 | First outcome takes over | `online_bias.next_bias` weight `max(lambda, 1/(n+1))` is 1 at n=0; the stored value is capped at +-60 (`online_bias.py:15-20`). The unit offset EWMA does the same (`shrinkage.ewma_update`). | New Wing correction went 0 to 60 to 60 to 43. One 0-min feedback took the estimate from 66 to 0.3 (`pipeline.py:84-96`). | Bounded-influence shrinkage: posterior-mean offset `n/(n+kappa) * mean`, each update's innovation clipped at `c * sigma` (Huber M-estimation; empirical Bayes). |
| F2 | Unseen unit starts from zero | An unseen unit gets offset 0 (`shrinkage.unit_offset`). A wing correction never sees a department-wide shift. Units `site|wing|dept` learn separately. | `new_shock` (Paediatrics in all wings) is invisible to the wing correction. A new site starts cold even when its wing has already shifted. | Hierarchical partial pooling with backoff: offset = sum over levels (wing, then dept\|wing, then site\|wing\|dept), each fitted on what its parents leave, each shrunk. An unseen node inherits its parents (Gelman and Hill, multilevel models). |
| F3 | Two correctors fight | V4 applies an additive minutes wing bias, then a log unit offset learned on what is left (`pipeline.py:766-779`). The wing key `bias:{wing}` has no model version, so it leaks across model swaps. | Documented overshoot (`pipeline.py:87-96`). | One corrector, one scale: the hierarchy of F2 replaces the V4 wing bias. It is version-keyed and on the log scale. |
| F4 | Additive fix for a proportional change | A minutes offset is constant, but the surge raised the slope, so the error grows with the queue. | New Wing residual slope +0.71 min per patient, against +0.15 and +0.20 for the other wings (analysis of `replay.csv`). | Multiplicative (log-scale) correction, which V4 offsets already use; F3 makes it the only corrector. A real slope change beyond that is flagged for retraining (F7). |
| F5 | Range width ignores the unit's own error size | The group margin needs at least 100 scores (`mondrian.py:176-186`). Otherwise the pooled margin and a shared pooled ACI alpha_t are used (`pipeline.py:874`). | New Wing width is 20 min (same as stable wings) while its residual sd is 19.5 (the width needed is about 50). | The same hierarchy for the scale: margin = shrunk blend of own and parent conformal quantile, `w = n/(n+kappa_s)`, plus a bounded ACI state per finest group, whose working alpha_t is used at every level. Long-run coverage holds for any base margin (Gibbs and Candes 2021; Angelopoulos, Candes and Tibshirani 2023). |
| F6 | Extrapolation only produces a text warning | `_warnings` (`pipeline.py:585-595`) flags inputs outside the training range, but the range is not changed. Trees are flat beyond the support and the linear part extends the old slope. | 61 of 141 July requests were outside the training range. | Support status as a Mondrian stratum: requests flagged out-of-support calibrate, and run ACI, in their own stratum, which backs off to pooled (group-conditional conformal, Romano 2019; Vovk Mondrian taxonomy). |
| F7 | Persistent change never reaches the model | Offsets patch the symptom. The model stays stale. | The surge persists for 2 or more months. | Change detection feeds a retrain trigger: a persistent large offset at any level (the existing `alert_median_log_ratio` of 0.2) feeds `monitoring/retrain_policy.should_retrain`. |
| F8 | One bad outcome contaminates the calibration set | A 0-minute outcome against a range of about 60 minutes gives a log score of about 4.1, against a typical 0.1. With few scores and a small ACI alpha_t, the conformal quantile is that one score. | In the build test, after about four 0-minute outcomes alpha_t fell to 0.04, the margin jumped from 0.125 to 3.76 and one range's high end went from 142 to 1736. One 0-min outcome already moved the headline estimate by 10.2% (the median only 4%). The old path has the same mechanism. | Bounded influence on the scale side too: cap each level's margin at c * sigma (the same declared constants; equivalent to winsorizing the scores at that bound, because a quantile of clipped scores is the clipped quantile). Location absorbs a real shift (it moves the band), scale handles the spread, and both are rate- and size-bounded. Flag-guarded: q_max=None keeps today's behaviour. |

All seven reduce to two reusable patterns, applied to location and to scale:

1. Hierarchical shrinkage with backoff. Every per-group statistic (offset, margin) is a blend of its own estimate and its parent's, weighted by its data, `n/(n+kappa)`. Unseen means n = 0, which means the parent's value, never 0 and never a guess.
2. Bounded online feedback control. Each update's innovation is clipped, and miscoverage is corrected per group by bounded ACI.

## Design

Scope and flag:

- The V3 path, all frozen results, ledger entries and NHAMCS are untouched. `tests/serving/golden_v3_predict.json` pins V3.
- A new flag `hierarchy.enabled` (default false) is in `config/v4/calibration.yaml`. With the flag off, V4 behaves as it does today.

Hierarchy levels:

- Location levels: `wing:W`, `wd:W|D`, `unit:S|W|D`.
- Scale levels: `S:{in|out}|D|W`, `S:{in|out}|W`, `S:{in|out}`, `pooled`. The `in|out` flag is the support status of the request. The finest scale group carries this flag. Calibration seed rows are treated as in-support.
- Offset: `hierarchical_offset` computes `sum_l k_l * m_l` with `k_l = n_l/(n_l + kappa_l)`. A missing key contributes 0, so the node inherits its parents.
- Margin: every level's conformal quantile is taken at the same working level `alpha_t`, the bounded-ACI state of the finest scale group. Then `blended_margin` blends from the top down, `q = w * q_own + (1 - w) * q_parent`, with `w = n/(n + kappa_s)`. So ACI controls the miss rate of the range actually shown.

Margin cap: each level's log-scale conformal quantile is capped at c*sigma before blending (equivalent to winsorizing the scores at that bound, since a quantile of clipped scores is the clipped quantile). The cap is flag-guarded and uses the same declared c and sigma; no new constant.
- Residuals: each level learns what the levels above it leave (sequential fitting). The split uses the offsets logged at prediction time, as the current V4 feedback already does for its single offset.
- Robust update: each level, on the log scale, moves by `m_new = m + w * clip(r - m, -c*sigma, +c*sigma)`, with `w = max(lambda, 1/(n+1))`. Here `m` is the current estimate and `r` is the new residual (not the ratio below). The bound is on the innovation, the move a single outcome can cause, not on the stored value. One outlier cannot take over an estimate. A persistent shift is still tracked, only at a bounded rate.

Constants, fixed before any evaluation run:

- `kappa_l = 1/r` for every location level, with ONE `r = 0.6547`. This is the frozen between-hospital variance ratio already registered in `results/v4/shrinkage_r.json`, the only real multi-unit variance estimate in the project (NHAMCS 2019 development data). It is not re-estimated on the clinic.
  Reason: the clinic's calm development months (Jan-Jun) contain almost no between-wing variation, so a ratio estimated there would be about 0 and the offsets could never learn a real shift.
- The clinic's own log-residual standard deviation `sigma` is estimated from the development months only (one-month-ahead out-of-fold residuals of the hybrid, Apr-Jun 2026 windows of `results/benchmarks/benchmark_predictions.csv`). `sigma` is written with `r` to `results/v4/hierarchy_r.json` (produced by `python -m opd.cli.hierarchy_r`, deterministic). The file's sha256 is 687257856a07b076d291565397e93366e018b778804facdc13ae1a82684f5027 and is recorded here instead of in the ledger. It is frozen before any stress run.
- `kappa_s = 25` scores. This is a declared choice, not tuned. A 25-score quantile has a coverage sd of about 0.08.
- `c = 3` (clip the innovation at +-c * sigma). This is the standard Huber-type bound. It is declared, not tuned.
- Bounded ACI keeps today's gamma 0.05 and bounds [0.02, 0.5]. ACI is keyed by the finest scale group. Its state `alpha_t` is the working level for every scale level (see Margin), never a shared pooled alpha.

F7 retrain trigger: any per-group alert from `live_monitor` (median log(estimate/actual)) that is held for at least 50 outcomes is passed into `should_retrain` as reason `persistent_group_shift`.

## Stress scenarios

One stress run, `python -m opd.cli.stress_replay --out results/v4/stress`, runs in-process with `ServingPipeline` and a SQLite store. It trains on Jan-May and calibrates on June. Feedback arrives 5 rows later.

| # | Scenario | Source |
|---|---|---|
| S1 | July surge (real-schema data, the e2e case) | existing data |
| S2 | Synthetic `surge` | existing generator regimes |
| S3 | Synthetic `recovery` (the shift reverses) | existing generator regimes |
| S4 | Synthetic `new_shock` (department shock, unseen dimension) | existing generator regimes |
| S5 | A brand-new site never seen | injected |
| S6 | Five 0-minute bad feedbacks at the start | injected |
| S7 | One unit's noise sd x2 | injected |

Arms: A = V4 today (flag off); B = V4 with the hierarchy (flag on).

Metrics per scenario: coverage overall, per wing and per unit; coverage over the first 20 outcomes of a new or shifted unit; MAE; the largest move of one estimate caused by one feedback; the number of outcomes until rolling-30 coverage is at least 0.75.

## Acceptance criteria

B must meet all of these. They are fixed by this amendment before the run.

1. Overall coverage stays in [0.75, 0.88] in every scenario.
2. The worst wing's coverage is at least A's + 0.10 in S1 and S2, and at least 0.70 in every scenario.
3. MAE is not worse than A by more than 5% in any scenario.
4. In S6, no single feedback moves the HEADLINE ESTIMATE (median plus margin, the number a patient sees) by more than 10%.
5. In S5, a new site's first-20 coverage is at least that of its wing's established units minus 0.10.
6. In S3, the offset decays after the reversal (no lock-in).

Rule: run once, no retuning. If B fails a criterion, the stress run is not repeated with changed constants. Sensitivity at half and double the constants (kappa_s, c, kappa_l) is reported, but it is not used to choose any value. If B fails a criterion, the failure is reported as it is, and a re-plan of that part is a new amendment.

## Limits

- Synthetic scenarios only: S2 to S4 are generator regimes, and S5 to S7 are injected. S1 is the replayed July data. None of them is a real clinic. They test the method.
- Slope changes: a large change in slope is only approximated by a multiplicative offset. The real fix is retraining, which F7 triggers.
- Long waits: coverage for the patients who wait longest cannot be guaranteed by any method (Barber et al.). Per-group long-run coverage is what bounded ACI controls.
- Sigma from calm months: `sigma` comes from the calm development months, so `c * sigma` may be small. A shift larger than the rate bound is followed over several outcomes, not at once. A persistent large offset raises the retrain alert (F7).
- Because of the cap, a range cannot widen by more than a factor of exp(c*sigma) beyond the offset-adjusted model band from calibration alone; a larger real change is absorbed by the offset (location) and, if persistent, raises the retrain alert (F7).
- The constants file has no ledger event (the ledger code is a frozen file); its hash is recorded in this document.

Frozen files touched: `calibration/mondrian.py` and `serving/pipeline.py` are matched by the frozen-file globs, so the frozen-tree hash recorded in the V4 final results no longer describes the current tree. The final results are not re-run or changed; the new code is behind a flag that is off by default.

## What this amendment does not change

No V3 code is changed. No final result, no `results/v4/final*` file, no ledger entry, and no NHAMCS code or result is changed. The change is behind the `hierarchy.enabled` flag, which is false by default.
