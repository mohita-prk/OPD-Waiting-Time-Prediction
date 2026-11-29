# Noise-shape fit to REAL waits (NHAMCS 2019, US emergency departments)

Generated from `noise_fit.json` only (`python -m opd.cli.synthesize_v2 fit`). Everything in this folder describes
REAL waits from 16,369 visits at 195 US hospitals. It feeds the SYNTHETIC generator
`src/opd/data/synthetic_v2.py`; it says nothing about outpatient clinics.

**Limit.** NHAMCS waits are US ED waits with median 15 min; the synthetic waits are 75-140 min with a linear signal. Only the dimensionless shape (CV, skew, tail index, hospital variance share) can be borrowed, never the scale; applying it to the synthetic outpatient-like data is an ASSUMPTION.

## The real wait
Median 15 min, mean 39.2, SD 74.7 (CV 1.91), skew 5.97,
p90 97, p99 343, max 1440.
Zero waits: 4.38% exactly 0, 8.09% at most 1 min, 11.92% at most 2 min.
Zero waits are a point mass, excluded from the continuous fits and put back as zero_share. Positive waits jittered by uniform(-0.5, 0.5) with a fixed seed before fitting (whole-minute ties).

## Families fitted to the positive waits
Best single family by KS distance: **lognormal**; best by AIC over all candidates: **lognormal_gpd**.
KS distance is the largest gap between fitted and empirical CDF; the quantile columns are fitted over empirical minus 1.

| Family | KS distance | AIC | p10 | p50 | p90 | p99 | p99.9 |
|---|---|---|---|---|---|---|---|
| lognormal | 0.0103 | 142,146 | -2.0% | +2.1% | -4.6% | +13.7% | +31.9% |
| gamma | 0.1043 | 145,687 | -40.9% | +42.7% | +3.9% | -33.3% | -56.9% |
| weibull | 0.0662 | 144,479 | -45.6% | +23.5% | +0.9% | -26.5% | -48.1% |
| loglogistic | 0.0230 | 142,632 | -0.8% | +1.4% | -6.9% | +75.9% | +342.5% |
| lognormal_gpd | 0.0103 | 142,125 | -2.0% | +2.1% | -4.6% | -0.3% | -3.0% |

Worst fits by KS distance: gamma (0.104) and weibull (0.066); the largest p99.9 error among the single families is loglogistic. A family that fits badly is a finding, not a bug.
Charts: `noise_fit_survival.png`, `noise_fit_qq_error.png`.

## Tail index
Method: Hill alpha (top-k order statistics) and generalised-Pareto shape xi (MLE over a threshold), positive waits. Hill alpha by k: k=50: 3.49, k=100: 2.43, k=200: 2.40, k=400: 2.30, k=800: 2.11, k=1600: 1.67. GPD xi by threshold quantile: q=0.8: +0.330, q=0.85: +0.293, q=0.9: +0.268, q=0.95: +0.352, q=0.975: +0.329, q=0.99: -0.054.
GPD xi ranges over [-0.054, +0.352] and Hill alpha over
[1.67, 3.49]; 95% CI for xi at q=0.95 (resampling hospitals):
[+0.237, +0.481]. Xi near 0 or below means no power-law tail (log-normal-like); alpha is only meaningful if it is stable across k, and the range above shows whether it is.
Chart: `noise_fit_tail_index.png`. The tail index is NOT well determined: it depends on the threshold and on the method.

## Hospital share of variance
One-way ANOVA on log1p(wait), all valid waits: ICC 0.370 (95% CI 0.314 to 0.421, resampling hospitals).
On log(positive wait): ICC 0.361 (95% CI 0.313 to 0.408);
between-hospital SD 0.817 on the log scale.

## Within-hospital shape
Log residual (hospital mean removed): SD 1.087, skew -0.109, excess kurtosis +0.630, KS vs normal 0.0246.
Fitted directly, the within-hospital tail is xi = +0.502. Multiplied by an independent hospital effect that overshoots the real marginal,
so the tail used by the generator was calibrated to the marginal quantiles instead (candidates by splice point, best first chosen by error):

| splice quantile | xi | beta | sum sq log error |
|---|---|---|---|
| 0.5 | +0.015 | 2.230 | 0.0014 |
| 0.6 | -0.009 | 2.312 | 0.0015 |
| 0.7 | -0.115 | 2.701 | 0.0017 |
| 0.8 | -0.262 | 3.301 | 0.0024 |
| 0.9 | -1.295 | 6.633 | 0.0035 |

Chosen: splice 0.5, xi +0.015, beta 2.230, ratio cap 86.2. Remaining quantile errors: p90 +0.3%, p95 -2.1%, p97.5 +0.2%, p99 +2.7%, p99.5 -1.3%, p99.9 -0.4%.

## How far is the Gaussian-noise assumption from reality?
Gaussian fitted to the real waits (mean 39.2, SD 74.7): KS distance 0.300; it puts 30.0% of waits below zero;
quantile errors p10 -2926%, p50 +161%, p90 +39%, p99 -38%, p99.9 -68%.
Real skew 5.97 against 0, excess kurtosis 55.7 against 0.
Robust z-quantiles (median, MAD) real against Gaussian: p1 -0.8 vs -2.3, p10 -0.7 vs -1.3, p50 0.0 vs 0.0, p90 4.6 vs 1.3, p99 18.4 vs 2.3, p99.9 46.1 vs 3.1.
