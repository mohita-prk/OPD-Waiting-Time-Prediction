# Selection run (synthetic)

SYNTHETIC data. Decision windows only: 2025-03, 2025-04, 2025-05, 2025-06, 2025-07, 2025-08, 2025-09, 2025-10. The final month was not read. Numbers are selection results, not claims (docs/EVALUATION_PROTOCOL.md).

| Candidate | MAE | Coverage | Width | Worst monthly coverage gap | vs HGB: delta MAE [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| baseline_simple | 122.64 | - | - | - | +115.03 [+107.69, +122.58] | WORSE |
| rf | 8.28 | - | - | - | +0.67 [+0.60, +0.74] | WORSE |
| hgb | 7.61 | - | - | - | - | comparator |
| ridge_scaled | 6.79 | - | - | - | -0.82 [-1.31, -0.37] | BETTER |
| prev_month_wing_mean | 24.07 | - | - | - | +16.46 [+15.75, +17.19] | WORSE |
| train_median | 25.13 | - | - | - | +17.52 [+16.44, +18.69] | WORSE |
| v2_g0 | 5.85 | 80.6% | 18 | 0.035 | -1.76 [-2.69, -0.95] | BETTER |
| v2_g0.005 | 5.84 | 80.1% | 18 | 0.003 | -1.77 [-2.70, -0.97] | BETTER |
| v2_g0.02 | 5.83 | 80.0% | 18 | 0.002 | -1.78 [-2.70, -0.97] | BETTER |
| v2_g0.05 | 5.86 | 80.0% | 18 | 0.002 | -1.75 [-2.68, -0.95] | BETTER |
| refit_g0 | 5.67 | 80.8% | 18 | 0.036 | -1.94 [-2.85, -1.13] | BETTER |
| refit_g0.005 | 5.65 | 80.1% | 18 | 0.004 | -1.96 [-2.87, -1.16] | BETTER |
| refit_g0.02 | 5.65 | 80.0% | 17 | 0.002 | -1.96 [-2.88, -1.16] | BETTER |
| refit_g0.05 | 5.67 | 80.0% | 18 | 0.002 | -1.94 [-2.86, -1.14] | BETTER |

**Chosen by rule 2.5:** recipe `refit`, step size 0.005 (`refit_g0.005`).
**Gate vs hgb: PASS.** MAE difference -1.96 min, 95% CI [-2.87, -1.16], verdict BETTER.

- MAE 5.65 vs champion 7.61 (needs <= 7.23): pass
- wing_mae: worst change -16.6% (Annexe), limit +5%: pass
- department_mae: worst change -25.4% (Orthopaedics), limit +5%: pass
- underestimation rate change -7.3%: pass
- coverage 80.1% in [70%, 90%]: pass
- MAE difference -1.96 min, 95% CI [-2.87, -1.16], verdict BETTER: pass

**Deployed recipe:** `refit_g0.005`

