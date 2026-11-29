# V4-4 gating stress replay: arm A (hierarchy off) against arm B (hierarchy on)

Mode: **gating**. SYNTHETIC OR REPLAYED SCENARIOS, NOT A REAL CLINIC: the gating scenarios are generator regimes (config/synth.yaml), the report-only July checks replay the project's labelled data. They test the method. These numbers describe how the method behaves on constructed or replayed streams; they say nothing about how any real clinic will behave.

Protocol: `docs/AMENDMENT_V4-4_HIERARCHY_REEVAL.md`, sha256 `d48207993f9c5339c8d25b82b5fce6066c482f27a1357e7c9ab70505d6d3f47c` (registered: `d48207993f9c5339c8d25b82b5fce6066c482f27a1357e7c9ab70505d6d3f47c`, match: True). Frozen constants: `results/v4/hierarchy_r.json` sha256 `687257856a07b076d291565397e93366e018b778804facdc13ae1a82684f5027`, r 0.6546527859653201, sigma 0.09109657769764047, c 3.0, kappa_s 25. Move bound B = k(1) c sigma = 0.1081253 (k(1) = 0.3956436); 1.25 B = 0.1351567.

A = V4 as it is today. B = hierarchy on. Both arms replay the same rows; feedback arrives 5 rows after its prediction. Synthetic seed 20261204, model random_state 43. Each scenario and arm ran in its own process (4 workers) with its own temporary SQLite store.

## Decision

**Any gate fails -> the flag stays off; no V4-5 on these seeds or constants.**

Failed gates (stated as they are, not rounded up): (4b). A criterion failure is final: nothing was retuned and the run is not repeated.

## Criteria result for B

| # | Criterion | Result | Numbers |
|---|---|---|---|
| 1 | overall coverage of B in [0.75, 0.88] in every gating scenario | **PASS** | S1' 0.8612; S2' 0.8139; S3' 0.7938; S4' 0.8062; S5' 0.8107; S6' 0.8250; S7' 0.8115 |
| 2 | worst-wing coverage of B >= min(A's worst wing + 0.10, 0.75) and >= 0.70 in every gating scenario | **PASS** | S1' A 0.7619 B 0.8529 (needs 0.7500 and 0.70); S2' A 0.7677 B 0.8051 (needs 0.7500 and 0.70); S3' A 0.7980 B 0.7883 (needs 0.7500 and 0.70); S4' A 0.7892 B 0.8015 (needs 0.7500 and 0.70); S5' A 0.7643 B 0.8051 (needs 0.7500 and 0.70); S6' A 0.7490 B 0.8000 (needs 0.7500 and 0.70); S7' A 0.6532 B 0.8090 (needs 0.7500 and 0.70) |
| 3a | MAE of the shown median of B <= 1.05 x that of A in every gating scenario | **PASS** | S1' A 8.391 B 8.158 ratio 0.9722; S2' A 8.447 B 7.695 ratio 0.9110; S3' A 6.638 B 6.670 ratio 1.0048; S4' A 6.549 B 6.263 ratio 0.9562; S5' A 8.458 B 8.051 ratio 0.9520; S6' A 8.226 B 4.953 ratio 0.6021; S7' A 9.757 B 9.149 ratio 0.9377 |
| 3b | headline MAE of B - 0.05 x max(0, Wbar_B - Wbar_A) <= 1.05 x headline MAE of A in every gating scenario (Wbar = mean(high - median) over the scored rows) | **PASS** | S1' A 8.816 B 8.875 Wbar A 14.744 B 16.239 adjusted B 8.800 limit 9.257 adjusted ratio 0.9983 (raw 1.0067); S2' A 8.418 B 7.762 Wbar A 14.343 B 13.568 adjusted B 7.762 limit 8.839 adjusted ratio 0.9221 (raw 0.9221); S3' A 6.601 B 6.664 Wbar A 11.351 B 11.212 adjusted B 6.664 limit 6.932 adjusted ratio 1.0095 (raw 1.0095); S4' A 6.712 B 6.462 Wbar A 11.174 B 10.826 adjusted B 6.462 limit 7.048 adjusted ratio 0.9627 (raw 0.9627); S5' A 8.484 B 8.134 Wbar A 14.452 B 14.478 adjusted B 8.133 limit 8.908 adjusted ratio 0.9586 (raw 0.9588); S6' A 11.553 B 5.373 Wbar A 34.522 B 10.514 adjusted B 5.373 limit 12.131 adjusted ratio 0.4651 (raw 0.4651); S7' A 9.801 B 9.246 Wbar A 16.646 B 16.271 adjusted B 9.246 limit 10.291 adjusted ratio 0.9433 (raw 0.9433) |
| 4a | S6': the largest |change of the total log offset| from any single feedback <= B = k(1) c sigma (+1e-9) | **PASS** | max |total_offset_move| of B 0.1081253 vs B = 0.1081253 (+1e-9) |
| 4b | S6': the largest |log ratio| of a probe's headline estimate over any single feedback <= 1.25 B | **FAIL** | max |log ratio| over probes and feedbacks 0.182310 vs 1.25 B = 0.1351567 (relative 0.2000) |
| 5 | S5': first-20 coverage of site-new >= (B's coverage of the established site's New-Wing rows over the same rows) - 0.10 | **PASS** | site-new first-20 0.9000 (n=20) vs established New-Wing 0.7778 (n=9) minus 0.10 |
| 6 | S3': mean |log offset| of New Wing over the last 20 recovery outcomes <= 0.5 x the peak |log offset| during surge | **PASS** | mean |log offset| last 20 recovery 0.0939 vs 0.5 x peak 0.3840 |

Boundaries count as met (a 1e-9 slack covers float rounding; 4a is B + 1e-9). Coverage is the share of outcomes inside the SHOWN range; MAE is of the shown (rounded to 0.1) estimate and median; the worst wing is the lowest coverage among the wings present, with no minimum count.

Largest |total_offset_move| of B in every gating scenario (4a is gated on S6' only; the others are shown for information): S1' 0.1081253; S2' 0.1081253; S3' 0.1081253; S4' 0.0985166; S5' 0.1081253; S6' 0.1081253; S7' 0.1081253.

## Per scenario: A against B (gating scenarios)

### S1': 'surge' months 7-8 at 5 rows per day

Rows replayed: 317.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 317 | 317 |
| overall coverage of the 80% range | 0.801 | 0.861 |
| coverage, Annexe | 0.863 (n=102) | 0.853 (n=102) |
| coverage, New Wing | 0.794 (n=68) | 0.868 (n=68) |
| coverage, Old Wing | 0.762 (n=147) | 0.864 (n=147) |
| worst-wing coverage | 0.762 | 0.853 |
| MAE of the headline estimate (min) | 8.82 | 8.88 |
| MAE of the shown median (min) | 8.39 | 8.16 |
| Wbar = mean(high - median) (min) | 14.74 | 16.24 |
| first-20 coverage, New Wing (n=20) | 0.750 | 0.750 |
| mean log offset, Annexe, last 20 | -0.013 | 0.037 |
| mean log offset, New Wing, last 20 | 0.063 | 0.306 |
| mean log offset, Old Wing, last 20 | -0.006 | 0.047 |
| share of requests outside the training range | 0.000 | 0.416 |

### S2': 'surge' months 7-8 at 20 rows per day

Rows replayed: 1268.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 1268 | 1268 |
| overall coverage of the 80% range | 0.804 | 0.814 |
| coverage, Annexe | 0.800 (n=390) | 0.805 (n=390) |
| coverage, New Wing | 0.768 (n=297) | 0.835 (n=297) |
| coverage, Old Wing | 0.824 (n=581) | 0.809 (n=581) |
| worst-wing coverage | 0.768 | 0.805 |
| MAE of the headline estimate (min) | 8.42 | 7.76 |
| MAE of the shown median (min) | 8.45 | 7.70 |
| Wbar = mean(high - median) (min) | 14.34 | 13.57 |
| first-20 coverage, New Wing (n=20) | 0.650 | 0.750 |
| mean log offset, Annexe, last 20 | -0.002 | 0.063 |
| mean log offset, New Wing, last 20 | 0.000 | 0.281 |
| mean log offset, Old Wing, last 20 | -0.013 | 0.031 |
| share of requests outside the training range | 0.000 | 0.422 |

### S3': 'surge' (7-8) THEN 'recovery' (9-10) at 20 rows per day, scored on the recovery part

Rows replayed: 2495.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 1227 | 1227 |
| overall coverage of the 80% range | 0.804 | 0.794 |
| coverage, Annexe | 0.813 (n=359) | 0.805 (n=359) |
| coverage, New Wing | 0.807 (n=274) | 0.788 (n=274) |
| coverage, Old Wing | 0.798 (n=594) | 0.790 (n=594) |
| worst-wing coverage | 0.798 | 0.788 |
| MAE of the headline estimate (min) | 6.60 | 6.66 |
| MAE of the shown median (min) | 6.64 | 6.67 |
| Wbar = mean(high - median) (min) | 11.35 | 11.21 |
| first-20 coverage, New Wing (n=20) | 0.700 | 0.600 |
| mean log offset, Annexe, last 20 | -0.002 | -0.042 |
| mean log offset, New Wing, last 20 | -0.023 | 0.094 |
| mean log offset, Old Wing, last 20 | -0.028 | -0.067 |
| peak |log offset| of New Wing during surge | 0.1819 | 0.3840 |
| mean |log offset| of New Wing, last 20 recovery outcomes | 0.0246 | 0.0939 |
| share of requests outside the training range | 0.000 | 0.183 |

### S4': 'new_shock' months 11-12 at 20 rows per day (Paediatrics +14 in every wing)

Rows replayed: 1166.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 1166 | 1166 |
| overall coverage of the 80% range | 0.797 | 0.806 |
| coverage, Annexe | 0.789 (n=351) | 0.806 (n=351) |
| coverage, New Wing | 0.801 (n=271) | 0.815 (n=271) |
| coverage, Old Wing | 0.800 (n=544) | 0.801 (n=544) |
| worst-wing coverage | 0.789 | 0.801 |
| MAE of the headline estimate (min) | 6.71 | 6.46 |
| MAE of the shown median (min) | 6.55 | 6.26 |
| Wbar = mean(high - median) (min) | 11.17 | 10.83 |
| first-20 coverage, Paediatrics (n=20) | 0.750 | 0.800 |
| mean log offset, Annexe, last 20 | 0.006 | 0.057 |
| mean log offset, New Wing, last 20 | -0.018 | 0.119 |
| mean log offset, Old Wing, last 20 | -0.026 | 0.023 |
| share of requests outside the training range | 0.000 | 0.391 |

### S5': 'surge' rows with a new site 'site-new' on every third row after row 30

Rows replayed: 1268.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 1268 | 1268 |
| overall coverage of the 80% range | 0.804 | 0.811 |
| coverage, Annexe | 0.803 (n=390) | 0.805 (n=390) |
| coverage, New Wing | 0.764 (n=297) | 0.822 (n=297) |
| coverage, Old Wing | 0.826 (n=581) | 0.809 (n=581) |
| worst-wing coverage | 0.764 | 0.805 |
| MAE of the headline estimate (min) | 8.48 | 8.13 |
| MAE of the shown median (min) | 8.46 | 8.05 |
| Wbar = mean(high - median) (min) | 14.45 | 14.48 |
| first-20 coverage, site-new (n=20) | 0.800 | 0.900 |
| mean log offset, Annexe, last 20 | -0.005 | 0.067 |
| mean log offset, New Wing, last 20 | 0.006 | 0.286 |
| mean log offset, Old Wing, last 20 | -0.014 | 0.034 |
| site-new first-20 coverage | 0.800 | 0.900 |
| established New-Wing rows, same span (B n=9) | 0.778 | 0.778 |
| share of requests outside the training range | 0.000 | 0.422 |

### S6': a stable baseline month 6 (model trained on months 1-4, calibrated on month 5), the first five feedbacks forced to 0 minutes, one probe per wing

Rows replayed: 600.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 600 | 600 |
| overall coverage of the 80% range | 0.800 | 0.825 |
| coverage, Annexe | 0.836 (n=195) | 0.800 (n=195) |
| coverage, New Wing | 0.842 (n=146) | 0.863 (n=146) |
| coverage, Old Wing | 0.749 (n=259) | 0.822 (n=259) |
| worst-wing coverage | 0.749 | 0.800 |
| MAE of the headline estimate (min) | 11.55 | 5.37 |
| MAE of the shown median (min) | 8.23 | 4.95 |
| Wbar = mean(high - median) (min) | 34.52 | 10.51 |
| mean log offset, Annexe, last 20 | 0.001 | -0.014 |
| mean log offset, New Wing, last 20 | 0.005 | 0.017 |
| mean log offset, Old Wing, last 20 | -0.004 | -0.020 |
| largest |total_offset_move| over all feedbacks | - | 0.108125 |
| largest |log ratio| of the headline, probe wing:Annexe | 2.1451 | 0.1001 |
| largest |log ratio| of the headline, probe wing:New Wing | 2.2146 | 0.1001 |
| largest |log ratio| of the headline, probe wing:Old Wing | 2.2392 | 0.1823 |
| share of requests outside the training range | 0.000 | 0.000 |

### S7': as S2' with the New Wing outcome noise doubled (surge noise_sd 8.0 -> 16.0)

Rows replayed: 1268.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 1268 | 1268 |
| overall coverage of the 80% range | 0.802 | 0.812 |
| coverage, Annexe | 0.828 (n=390) | 0.813 (n=390) |
| coverage, New Wing | 0.653 (n=297) | 0.815 (n=297) |
| coverage, Old Wing | 0.861 (n=581) | 0.809 (n=581) |
| worst-wing coverage | 0.653 | 0.809 |
| MAE of the headline estimate (min) | 9.80 | 9.25 |
| MAE of the shown median (min) | 9.76 | 9.15 |
| Wbar = mean(high - median) (min) | 16.65 | 16.27 |
| first-20 coverage, New Wing (n=20) | 0.550 | 0.700 |
| mean log offset, Annexe, last 20 | -0.002 | 0.063 |
| mean log offset, New Wing, last 20 | -0.005 | 0.264 |
| mean log offset, Old Wing, last 20 | -0.013 | 0.031 |
| share of requests outside the training range | 0.000 | 0.422 |

## Report only: July real-schema regression checks (NOT gating)

These two V4-3 scenarios were used to design the fix, so they cannot gate. They are shown only to see that nothing regressed. No verdict is drawn from them.

### S1-July: REPORT ONLY: July surge, real-schema labelled data (trained Jan-May, calibrated June)

Rows replayed: 141.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 141 | 141 |
| overall coverage of the 80% range | 0.773 | 0.858 |
| coverage, Annexe | 0.818 (n=44) | 0.886 (n=44) |
| coverage, New Wing | 0.568 (n=37) | 0.811 (n=37) |
| coverage, Old Wing | 0.867 (n=60) | 0.867 (n=60) |
| worst-wing coverage | 0.568 | 0.811 |
| MAE of the headline estimate (min) | 7.96 | 7.43 |
| MAE of the shown median (min) | 7.47 | 6.92 |
| Wbar = mean(high - median) (min) | 11.50 | 12.92 |
| first-20 coverage, New Wing (n=20) | 0.450 | 0.650 |
| mean log offset, Annexe, last 20 | 0.009 | 0.035 |
| mean log offset, New Wing, last 20 | 0.103 | 0.302 |
| mean log offset, Old Wing, last 20 | 0.009 | 0.044 |
| share of requests outside the training range | 0.000 | 0.433 |

### S5-July: REPORT ONLY: July rows with 'site-new' on every second row after the first 40

Rows replayed: 141.

| metric | A (hierarchy off) | B (hierarchy on) |
|---|---|---|
| outcomes scored | 141 | 141 |
| overall coverage of the 80% range | 0.787 | 0.837 |
| coverage, Annexe | 0.864 (n=44) | 0.864 (n=44) |
| coverage, New Wing | 0.541 (n=37) | 0.784 (n=37) |
| coverage, Old Wing | 0.883 (n=60) | 0.850 (n=60) |
| worst-wing coverage | 0.541 | 0.784 |
| MAE of the headline estimate (min) | 7.90 | 7.77 |
| MAE of the shown median (min) | 7.62 | 7.42 |
| Wbar = mean(high - median) (min) | 11.42 | 13.25 |
| first-20 coverage, site-new (n=20) | 0.800 | 0.950 |
| mean log offset, Annexe, last 20 | 0.014 | 0.044 |
| mean log offset, New Wing, last 20 | 0.063 | 0.290 |
| mean log offset, Old Wing, last 20 | 0.007 | 0.049 |
| share of requests outside the training range | 0.000 | 0.433 |

## Judgement calls and limits

- One synthetic model (baseline months 1-5, calibration month 6, 20 rows per day) serves S1', S2'-S5' and S7'; S1' differs only in its replay density (5 rows per day). S6' has its own model (months 1-4, calibration month 5) so that the replayed baseline month 6 is neither training nor calibration data.
- The July regression models are the V4-3 models (config seed 42); the synthetic models use random_state 43.
- S5' new-site rows: positions 32, 35, 38, ... (every third row after the first 30), no random numbers.
- Wbar uses the shown median and the shown upper end of the range. 4a is gated on S6' only.
- The explanation (drivers) step is skipped for speed, as in V4-3; it does not enter the range or the estimate.
- Coverage values on small counts move in steps of 1/n; read the n next to each number.
- each scenario x arm is a pure function of its rows, model directory and settings and runs in its own process with its own SQLite store: the numbers do not depend on the worker count or the order of the jobs (verified on the smoke run only).
- By design the B side buys worst-wing coverage where A fails at a cost of roughly 2 to 5 percent in headline MAE. If point accuracy matters more than honest ranges, the flag should stay off.

Seeds and versions: see `stress_v44_results.json` (meta). Runtime 308.0 s.
