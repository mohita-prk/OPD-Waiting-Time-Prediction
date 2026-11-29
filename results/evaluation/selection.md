# Selection run (real)

Decision windows only: 2026-04, 2026-05, 2026-06, 2026-07. The final month was not read. Numbers are selection results, not claims (docs/EVALUATION_PROTOCOL.md).

| Candidate | MAE | Coverage | Width | Worst monthly coverage gap | vs HGB: delta MAE [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| baseline_simple | 86.39 | - | - | - | +77.88 [+68.33, +88.67] | WORSE |
| rf | 9.37 | - | - | - | +0.85 [+0.58, +1.12] | WORSE |
| hgb | 8.52 | - | - | - | - | comparator |
| ridge_scaled | 6.51 | - | - | - | -2.01 [-2.62, -1.45] | BETTER |
| prev_month_wing_mean | 23.78 | - | - | - | +15.26 [+13.89, +16.73] | WORSE |
| train_median | 23.64 | - | - | - | +15.12 [+13.69, +16.65] | WORSE |
| v2_g0 | 5.38 | 79.2% | 15 | 0.169 | -3.14 [-4.78, -1.71] | BETTER |
| v2_g0.005 | 5.38 | 80.0% | 15 | 0.105 | -3.14 [-4.78, -1.71] | BETTER |
| v2_g0.02 | 5.40 | 80.0% | 16 | 0.041 | -3.11 [-4.73, -1.71] | BETTER |
| v2_g0.05 | 5.43 | 79.6% | 16 | 0.020 | -3.09 [-4.70, -1.69] | BETTER |
| refit_g0 | 5.42 | 78.5% | 15 | 0.190 | -3.10 [-4.71, -1.69] | BETTER |
| refit_g0.005 | 5.44 | 78.7% | 16 | 0.126 | -3.08 [-4.68, -1.70] | BETTER |
| refit_g0.02 | 5.50 | 79.8% | 17 | 0.027 | -3.02 [-4.58, -1.67] | BETTER |
| refit_g0.05 | 5.65 | 79.8% | 19 | 0.006 | -2.87 [-4.36, -1.56] | BETTER |

**Chosen by rule 2.5:** recipe `v2`, step size 0.05 (`v2_g0.05`).
**Gate vs hgb: PASS.** MAE difference -3.09 min, 95% CI [-4.70, -1.69], verdict BETTER.

- MAE 5.43 vs champion 8.52 (needs <= 8.09): pass
- wing_mae: worst change -22.4% (Annexe), limit +5%: pass
- department_mae: worst change -34.9% (Orthopaedics), limit +5%: pass
- underestimation rate change -9.3%: pass
- coverage 79.6% in [70%, 90%]: pass
- MAE difference -3.09 min, 95% CI [-4.70, -1.69], verdict BETTER: pass

**Deployed recipe:** `v2_g0.05`

