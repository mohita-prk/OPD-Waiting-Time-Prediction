# Benchmark (decision windows): rolling backtest, April to July 2026

Windows: 2026-04, 2026-05, 2026-06, 2026-07. Each month is predicted from earlier months only. Waits are in minutes. 'Told too short' = predicted 15+ minutes below actual.

| Model | MAE | Bias | Told too short | MAE Apr-Jun | MAE Jul | New Wing MAE Jul | 80% range coverage | Mean range width |
|---|---|---|---|---|---|---|---|---|
| Queue formula only | 86.39 | +62.90 | 30.8% | 78.75 | 112.59 | 130.8 | - | - |
| Old: Random Forest | 9.37 | -4.21 | 12.3% | 6.04 | 20.78 | 43.7 | - | - |
| Old: HistGradientBoosting | 8.52 | -4.02 | 10.7% | 5.32 | 19.45 | 42.4 | - | - |
| ridge_scaled | 6.51 | -2.96 | 7.9% | 4.17 | 14.51 | 36.6 | - | - |
| prev_month_wing_mean | 23.78 | -7.99 | 37.0% | 18.84 | 40.71 | 65.3 | - | - |
| train_median | 23.64 | -9.15 | 37.3% | 18.53 | 41.17 | 67.5 | - | - |
| Erlang (M/M/c) formula only | 84.58 | +54.15 | 39.3% | 77.91 | 107.45 | 125.9 | - | - |
| Quantile GBM (no baseline) | 8.88 | -4.10 | 11.5% | 5.61 | 20.08 | 44.1 | 65.4% | 20 min |
| Gamma GLM (fallback) | 6.75 | -0.74 | 5.4% | 5.11 | 12.39 | 25.7 | 74.5% | 19 min |
| Hybrid (raw range) | 6.29 | -2.54 | 6.2% | 4.22 | 13.37 | 35.1 | 65.9% | 12 min |
| Hybrid + conformal | 6.29 | -0.68 | 5.6% | 4.51 | 12.38 | 33.1 | 78.7% | 16 min |
| Hybrid + conformal + online correction | 5.38 | +1.90 | 1.4% | 4.64 | 7.92 | 14.4 | 79.2% | 15 min |

## Promotion gate: Hybrid + conformal + online correction vs Old: HistGradientBoosting

**PASS**

- MAE 5.38 vs champion 8.52 (needs <= 8.09): pass
- wing_mae: worst change -22.8% (Annexe), limit +5%: pass
- department_mae: worst change -35.5% (Orthopaedics), limit +5%: pass
- underestimation rate change -9.3%: pass
- coverage 79.2% in [70%, 90%]: pass
- MAE difference -3.14 min, 95% CI [-4.78, -1.71], verdict BETTER: pass

These are the windows decisions may read. August is reserved for the final test (`docs/EVALUATION_PROTOCOL.md`). The earlier project's published numbers (Random Forest 9.32, HGB 6.50 on its own protocol) were reproduced in `results/stage1_baseline.md`.
