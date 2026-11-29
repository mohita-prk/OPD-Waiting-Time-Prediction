# V4 stress replay: arm A (hierarchy off) against arm B (hierarchy on)

Mode: **real**. SYNTHETIC OR REPLAYED SCENARIOS, NOT A REAL CLINIC: S2-S4 and S7 are generator regimes, S1, S5 and S6 replay the project's labelled data. They test the method. These numbers describe how the method behaves on these constructed or replayed streams; they say nothing about how any real clinic will behave.

A = V4 as it is today (hierarchy.enabled false). B = hierarchy on, with r and sigma read unchanged from `results/v4/hierarchy_r.json` (sha256 `687257856a07b076...`), kappa_s 25, c 3.0. B_low and B_high (c and kappa_s halved and doubled) are report only and are never used to judge a criterion. Both arms replay the same rows; feedback arrives 5 rows after its prediction.

## Criteria, as declared before the run

1. overall coverage of B in [0.75, 0.88] in every scenario
2. worst-wing coverage of B >= A + 0.10 in S1 and S2, and >= 0.70 in every scenario
3. MAE of B <= 1.05 * MAE of A in every scenario
4. S6: the largest relative single-feedback move of the headline estimate of the probe is <= 10% for B
5. S5: B's first-20 coverage for site-new >= (B's coverage of the established site's New-Wing rows over the same rows) - 0.10
6. S3: the mean |log offset| of New Wing over the last 20 recovery outcomes <= 0.5 * the peak |log offset| during surge

Boundaries count as met. Coverage is the share of outcomes inside the shown range; the worst wing is the lowest coverage among the wings present, with no minimum count. See the module docstring of `src/opd/cli/stress_replay.py` for the full measurement rules.

## Criteria result for B

| # | Criterion | Result | Numbers |
|---|---|---|---|
| 1 | overall coverage of B in [0.75, 0.88] in every scenario | **FAIL** | S1 0.844 ok; S2 0.806 ok; S3 0.805 ok; S4 0.808 ok; S5 0.830 ok; S6 0.894 OUT; S7 0.805 ok |
| 2 | worst-wing coverage of B >= A + 0.10 in S1 and S2, and >= 0.70 in every scenario | **FAIL** | S1 A 0.568 B 0.811 (gain ok); S2 A 0.791 B 0.803 FAIL (gain FAIL); S3 A 0.800 B 0.801; S4 A 0.793 B 0.806; S5 A 0.541 B 0.811; S6 A 0.774 B 0.868; S7 A 0.744 B 0.803 |
| 3 | MAE of B <= 1.05 * MAE of A in every scenario | **FAIL** | S1 A 7.96 B 8.51 ratio 1.069 FAIL; S2 A 8.63 B 8.49 ratio 0.984; S3 A 6.50 B 6.93 ratio 1.066 FAIL; S4 A 6.93 B 7.04 ratio 1.016; S5 A 7.90 B 8.34 ratio 1.056 FAIL; S6 A 95.71 B 9.36 ratio 0.098; S7 A 9.83 B 9.98 ratio 1.015 |
| 4 | S6: the largest relative single-feedback move of the headline estimate of the probe is <= 10% for B | **FAIL** | largest relative move of the probe estimate (B) = 0.2740 (limit 0.10) |
| 5 | S5: B's first-20 coverage for site-new >= (B's coverage of the established site's New-Wing rows over the same rows) - 0.10 | **PASS** | site-new first-20 1.000 (n=20) vs established New-Wing 0.571 (n=7), allowed gap 0.10 |
| 6 | S3: the mean |log offset| of New Wing over the last 20 recovery outcomes <= 0.5 * the peak |log offset| during surge | **PASS** | mean |offset| last 20 recovery 0.1148 vs 0.5 x peak 0.5113 |

**B does not meet all six criteria.** Failed: (1), (2), (3), (4). The failures are reported as they are; nothing was retuned and the run is not repeated.

## Per scenario: A against B

### S1: July surge, real-schema labelled data (trained Jan-May, calibrated June)

Rows replayed: 141.

| metric | A | B |
|---|---|---|
| outcomes scored | 141 | 141 |
| overall coverage (80% range) | 0.773 | 0.844 |
| coverage Annexe | 0.818 (n=44) | 0.864 (n=44) |
| coverage New Wing | 0.568 (n=37) | 0.811 (n=37) |
| coverage Old Wing | 0.867 (n=60) | 0.850 (n=60) |
| worst-wing coverage | 0.568 | 0.811 |
| MAE of the headline estimate (min) | 7.96 | 8.51 |
| first-20 coverage, New Wing (n=20) | 0.450 | 0.700 |
| outcomes until rolling-30 coverage >= 0.75, New Wing | - | 30 |
| outcomes until rolling-30 coverage >= 0.75 (first time) | 30 | 39 |
| ... and staying there (report only) | 140 | 39 |
| mean log offset, Annexe, last 20 | 0.009 | 0.039 |
| mean log offset, New Wing, last 20 | 0.103 | 0.300 |
| mean log offset, Old Wing, last 20 | 0.009 | 0.047 |
| share of requests outside the training range | 0.000 | 0.433 |

Report only (halved and doubled c and kappa_s; not used for any verdict):

| metric | B | B_low | B_high |
|---|---|---|---|
| overall coverage (80% range) | 0.844 | 0.816 | 0.837 |
| worst-wing coverage | 0.811 | 0.730 | 0.784 |
| MAE of the headline estimate (min) | 8.51 | 8.79 | 8.45 |

### S2: synthetic 'surge' months 7-8 on a model trained on the baseline regime

Rows replayed: 2469.

| metric | A | B |
|---|---|---|
| outcomes scored | 2469 | 2469 |
| overall coverage (80% range) | 0.802 | 0.806 |
| coverage Annexe | 0.791 (n=751) | 0.808 (n=751) |
| coverage New Wing | 0.811 (n=544) | 0.807 (n=544) |
| coverage Old Wing | 0.805 (n=1174) | 0.803 (n=1174) |
| worst-wing coverage | 0.791 | 0.803 |
| MAE of the headline estimate (min) | 8.63 | 8.49 |
| first-20 coverage, New Wing (n=20) | 0.600 | 0.600 |
| outcomes until rolling-30 coverage >= 0.75, New Wing | 33 | 33 |
| outcomes until rolling-30 coverage >= 0.75 (first time) | 37 | 51 |
| ... and staying there (report only) | - | - |
| mean log offset, Annexe, last 20 | -0.027 | 0.015 |
| mean log offset, New Wing, last 20 | -0.011 | 0.274 |
| mean log offset, Old Wing, last 20 | -0.001 | 0.078 |
| share of requests outside the training range | 0.000 | 0.430 |

Report only (halved and doubled c and kappa_s; not used for any verdict):

| metric | B | B_low | B_high |
|---|---|---|---|
| overall coverage (80% range) | 0.806 | 0.806 | 0.807 |
| worst-wing coverage | 0.803 | 0.805 | 0.803 |
| MAE of the headline estimate (min) | 8.49 | 8.49 | 8.49 |

### S3: synthetic 'surge' (7-8) THEN 'recovery' (9-10) as one stream; scored on the recovery part

Rows replayed: 4942.

| metric | A | B |
|---|---|---|
| outcomes scored | 2473 | 2473 |
| overall coverage (80% range) | 0.803 | 0.805 |
| coverage Annexe | 0.800 (n=759) | 0.801 (n=759) |
| coverage New Wing | 0.800 (n=560) | 0.809 (n=560) |
| coverage Old Wing | 0.806 (n=1154) | 0.805 (n=1154) |
| worst-wing coverage | 0.800 | 0.801 |
| MAE of the headline estimate (min) | 6.50 | 6.93 |
| first-20 coverage, New Wing (n=20) | 0.750 | 0.750 |
| outcomes until rolling-30 coverage >= 0.75, New Wing | 31 | 32 |
| outcomes until rolling-30 coverage >= 0.75 (first time) | 43 | 63 |
| ... and staying there (report only) | 2471 | 2471 |
| mean log offset, Annexe, last 20 | -0.017 | -0.030 |
| mean log offset, New Wing, last 20 | -0.012 | 0.115 |
| mean log offset, Old Wing, last 20 | -0.020 | -0.057 |
| peak |log offset| New Wing during surge | 0.232 | 0.511 |
| mean |log offset| New Wing, last 20 recovery | 0.018 | 0.115 |
| surge part: coverage / MAE | 0.802 / 8.63 | 0.806 / 8.49 |
| share of requests outside the training range | 0.000 | 0.220 |

### S4: synthetic 'new_shock' months 11-12 (Paediatrics +14 in every wing)

Rows replayed: 2414.

| metric | A | B |
|---|---|---|
| outcomes scored | 2414 | 2414 |
| overall coverage (80% range) | 0.807 | 0.808 |
| coverage Annexe | 0.793 (n=744) | 0.806 (n=744) |
| coverage New Wing | 0.822 (n=540) | 0.811 (n=540) |
| coverage Old Wing | 0.808 (n=1130) | 0.808 (n=1130) |
| worst-wing coverage | 0.793 | 0.806 |
| MAE of the headline estimate (min) | 6.93 | 7.04 |
| first-20 coverage, Paediatrics (n=20) | 0.750 | 0.800 |
| outcomes until rolling-30 coverage >= 0.75, Paediatrics | 30 | 30 |
| outcomes until rolling-30 coverage >= 0.75 (first time) | 33 | 46 |
| ... and staying there (report only) | 2355 | 2298 |
| mean log offset, Annexe, last 20 | 0.012 | 0.075 |
| mean log offset, New Wing, last 20 | -0.002 | 0.173 |
| mean log offset, Old Wing, last 20 | -0.001 | 0.073 |
| share of requests outside the training range | 0.000 | 0.360 |

Report only (halved and doubled c and kappa_s; not used for any verdict):

| metric | B | B_low | B_high |
|---|---|---|---|
| overall coverage (80% range) | 0.808 | 0.810 | 0.807 |
| worst-wing coverage | 0.806 | 0.809 | 0.805 |
| MAE of the headline estimate (min) | 7.04 | 6.91 | 7.05 |

### S5: S1 rows with a brand-new site 'site-new' on every second row after the first 40

Rows replayed: 141.

| metric | A | B |
|---|---|---|
| outcomes scored | 141 | 141 |
| overall coverage (80% range) | 0.787 | 0.830 |
| coverage Annexe | 0.864 (n=44) | 0.841 (n=44) |
| coverage New Wing | 0.541 (n=37) | 0.811 (n=37) |
| coverage Old Wing | 0.883 (n=60) | 0.833 (n=60) |
| worst-wing coverage | 0.541 | 0.811 |
| MAE of the headline estimate (min) | 7.90 | 8.34 |
| first-20 coverage, site-new (n=20) | 0.800 | 1.000 |
| outcomes until rolling-30 coverage >= 0.75, site-new | 32 | 30 |
| outcomes until rolling-30 coverage >= 0.75 (first time) | 30 | 39 |
| ... and staying there (report only) | 74 | 39 |
| mean log offset, Annexe, last 20 | 0.014 | 0.045 |
| mean log offset, New Wing, last 20 | 0.063 | 0.288 |
| mean log offset, Old Wing, last 20 | 0.007 | 0.049 |
| site-new first-20 coverage | 0.800 | 1.000 |
| established New-Wing rows, same span (n) | 0.429 (n=7) | 0.571 (n=7) |
| all established rows, same span (report only) | 0.737 | 0.684 |
| share of requests outside the training range | 0.000 | 0.433 |

### S6: stable calibration-month (June) rows, the first five feedbacks forced to 0 minutes

Rows replayed: 161.

| metric | A | B |
|---|---|---|
| outcomes scored | 161 | 161 |
| overall coverage (80% range) | 0.801 | 0.894 |
| coverage Annexe | 0.774 (n=53) | 0.868 (n=53) |
| coverage New Wing | 0.806 (n=36) | 0.944 (n=36) |
| coverage Old Wing | 0.819 (n=72) | 0.889 (n=72) |
| worst-wing coverage | 0.774 | 0.868 |
| MAE of the headline estimate (min) | 95.71 | 9.36 |
| outcomes until rolling-30 coverage >= 0.75 (first time) | 33 | 41 |
| ... and staying there (report only) | - | 41 |
| mean log offset, Annexe, last 20 | -0.103 | 0.028 |
| mean log offset, New Wing, last 20 | -0.135 | -0.012 |
| mean log offset, Old Wing, last 20 | -0.068 | -0.026 |
| largest single-feedback move of the probe estimate | 27.1011 | 0.2740 |
| ... over the first five forced feedbacks only | 27.1011 | 0.2740 |
| share of requests outside the training range | 0.000 | 0.000 |

### S7: as S2 with the New Wing outcome noise doubled (surge noise_sd 8.0 -> 16.0)

Rows replayed: 2469.

| metric | A | B |
|---|---|---|
| outcomes scored | 2469 | 2469 |
| overall coverage (80% range) | 0.800 | 0.805 |
| coverage Annexe | 0.816 (n=751) | 0.810 (n=751) |
| coverage New Wing | 0.744 (n=544) | 0.803 (n=544) |
| coverage Old Wing | 0.816 (n=1174) | 0.803 (n=1174) |
| worst-wing coverage | 0.744 | 0.803 |
| MAE of the headline estimate (min) | 9.83 | 9.98 |
| first-20 coverage, New Wing (n=20) | 0.500 | 0.500 |
| outcomes until rolling-30 coverage >= 0.75, New Wing | 52 | 39 |
| outcomes until rolling-30 coverage >= 0.75 (first time) | 37 | 51 |
| ... and staying there (report only) | - | 2415 |
| mean log offset, Annexe, last 20 | -0.027 | 0.015 |
| mean log offset, New Wing, last 20 | -0.025 | 0.237 |
| mean log offset, Old Wing, last 20 | -0.001 | 0.078 |
| share of requests outside the training range | 0.000 | 0.430 |

## Judgement calls and limits

- Scoring uses the SHOWN range and headline estimate (rounded to 0.1, as a patient sees them); the S6 probe uses the unrounded logged estimate.
- S5 criterion 5 compares against the established site's New-Wing rows over the same span; that set can be small (its size is printed). The coverage of all established rows in the span is shown beside it.
- S6 scores coverage and MAE against the TRUE waits; only the feedback of the first five rows was forced to 0.
- S3 criteria 1 to 3 use the recovery part only. The New Wing shift stays +14 minutes in recovery, so the offset has not returned to zero by design of the generator; criterion 6 compares it with the surge peak as declared.
- The explanation (drivers) step is skipped in the harness for speed; it does not enter the range or the estimate.
- Coverage values on small counts move in steps of 1/n; read the n next to each number.

Seeds and versions: see `stress_results.json` (meta). Runtime 3442.8 s.
