# Stage 1 baseline: the project before any change

Recorded on 2026-11-26 from a clean copy of commit `4980b72` ("Submit MP224 OPD Waiting Time Prediction").

| Check | Result |
|---|---|
| Python tests | 49 passed in 122 s (Python 3.12.13, all pinned requirements installed unchanged) |
| Frontend | `npm ci`, `oxlint`, `tsc -b && vite build` all succeeded (React 19, Vite 8) |
| Files in the base folder | 118; SHA-256 of every file recorded in `handoff/base_checksums.txt` |
| Base folder after all v2 work | verified byte-identical to that snapshot |

Numbers the old project reported, reproduced exactly by the new backtest harness on the old protocol
(train file + first 70% of the later file, test on the last 30% = 90 rows):

| Model | MAE | New Wing MAE | MAE on waits > 140 min |
|---|---|---|---|
| Random Forest (old v2, promoted champion) | 9.32 | 19.67 | 17.55 |
| HistGradientBoosting (old challenger, not promoted) | 6.50 | 12.67 | 9.88 |

Issues found in the original that v2 addresses (see the project plan for the full list): champion
version hard-coded to 2, fixed counts (12 typos, 250 rows) and row positions (360-469) in the cleaning
and validation code, random validation split on time-ordered data, a `/health` that always says "ok",
the model and MLflow database baked into the image, a missing DVC remote, a 120-minute scale in the
frontend bar, and an absolute path from one laptop inside a report.
