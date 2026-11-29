# v2 reassessment (POST HOC: protocol applied after the fact; all windows previously seen)

The original v2 benchmark, re-read with 95% day-block confidence intervals. These windows were all seen when v2 was built (hyperparameters were tuned on April-June, the structure and gate also used July and August), so this describes old evidence. It is not a test. Negative delta = v2 better.

| Window | v2 MAE | HGB MAE | v2 - HGB [95% CI] | Verdict vs HGB | v2 - RF [95% CI] | Verdict vs RF | v2 coverage [95% CI] | n rows |
|---|---|---|---|---|---|---|---|---|
| 2026-04 | 4.79 | 5.70 | -0.91 [-1.37, -0.43] | BETTER | -1.90 [-2.37, -1.41] | BETTER | 82.4% [76.7%, 87.6%] | 170 |
| 2026-05 | 4.76 | 5.58 | -0.82 [-1.56, -0.19] | BETTER | -0.88 [-1.70, -0.09] | BETTER | 84.2% [78.7%, 89.1%] | 152 |
| 2026-06 | 4.35 | 4.79 | -0.44 [-0.91, +0.08] | NO DETECTABLE DIFFERENCE | -1.38 [-1.91, -0.70] | BETTER | 82.6% [76.2%, 88.8%] | 161 |
| 2026-07 | 7.85 | 19.45 | -11.60 [-14.57, -8.45] | BETTER | -12.93 [-16.21, -9.56] | BETTER | 63.1% [55.4%, 70.3%] | 141 |
| 2026-08 | 8.09 | 7.08 | +1.02 [-0.09, +2.18] | NO DETECTABLE DIFFERENCE | -0.18 [-1.35, +1.17] | NO DETECTABLE DIFFERENCE | 93.7% [90.0%, 97.6%] | 159 |
| ALL MONTHS | 5.91 | 8.24 | -2.33 [-3.75, -1.10] | BETTER | -3.23 [-4.69, -1.94] | BETTER | 81.6% [77.8%, 85.1%] | 783 |
| WITHOUT LAST MONTH | 5.36 | 8.54 | -3.18 [-4.82, -1.75] | BETTER | -4.01 [-5.77, -2.48] | BETTER | 78.5% [74.4%, 82.4%] | 624 |

## Reading

- The pooled result against HGB: BETTER (delta -2.33 min); without 2026-08: BETTER.
- 2026-08 alone against HGB: NO DETECTABLE DIFFERENCE (delta +1.02 min).
- A single month has about 150 visits over 30 days, so most single-month verdicts are expected to be NO DETECTABLE DIFFERENCE; the pooled rows carry the weight.

