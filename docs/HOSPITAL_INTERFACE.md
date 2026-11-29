# Hospital interface

> **Synthetic data.** The project has no real hospital data. The Real tab shows the project's own labelled history; every other tab is generated. Nothing here says how a real clinic will behave, and nothing should be used for clinical or operational decisions.

## The two interfaces

The web app opens on a landing screen with two cards.

| Interface | Address | Who it is for | What it does |
|---|---|---|---|
| User interface | `/user` | A patient or front-desk user | Fill in one visit and get the estimated wait, an 80% range, what drives it and any warnings. Unchanged from before. |
| Hospital interface | `/hospital/real` | Staff and the people who run the model (MLOps) | Check the model on data, try your own hospital's settings, and watch for drift. It is not another prediction form. |

Both show a header with the interface switch, the API status and chips naming the outputs of that mode. In the hospital interface the chips jump to the matching section of the page.

The model predicts **a patient's waiting time at arrival, in minutes**, from the queue and staffing at that moment. It does not look days ahead.

## The five hospital tabs

| Tab | What it does |
|---|---|
| Real data | The project's labelled history, scored as an **out-of-time backtest**: each month is predicted using only earlier months. No number comes from rows the model was trained on. |
| Random data | Generates visits from eight controls (number of patients, average queue, noise, surge share, doctors, wings, consult time, seed), scores them with the deployed model and shows the same outputs. Settings that make little sense (for example most waits stuck at the 5-minute floor) get a warning. |
| Simulate my hospital | You describe your hospital (doctors, wings, patients a day, consult time, a preset: calm, busy, surge, or new wing opens). The lab makes a past (history, not scored) and future days, forecasts the future days, and can show the simulated truth next to the forecast. |
| Monitoring | Drift against the early reference months, error by segment, a confidence interval, champion against challenger, a retrain decision and a downloadable JSON report. Works on real, random or simulated data. |
| How it works | A diagram of the data flow, what the model is, what it cannot do, and how monitoring leads to a retrain. |

## What each output means

Every tab shows the same panel, built by one function (`src/opd/lab/panel.py`), so the numbers mean the same thing everywhere.

- **Regression.** The predicted minutes against the real wait: average error (MAE), median error, RMSE, R squared, bias (predicted minus actual; negative means patients were told too short) and the share of visits within 5 and within 10 minutes.
- **Classification.** The wait is turned into three classes: Low (under 45 min), Moderate (45 to 89), High (90 or more). You get the 3x3 confusion matrix with precision, recall and F1 per class and overall. Two yes/no reports follow: "busy" (actual 90 min or more) and "quick" (actual 15 min or less), with true and false positives and negatives.
- **Sure / Unsure / Wrong.** Each prediction is judged **after the fact** by its error: Sure is within 5 minutes, Unsure is 5 to 15, Wrong is over 15. **This is not a confidence score.** The model does not say beforehand how sure it is; the label is only given once the real wait is known. It is broken down by history (a wing with few earlier rows counts as new), by how long the real wait was, and by how many similar earlier rows exist (strong, medium, weak).
- **Worst misses.** The ten predictions furthest from the real wait, with their date, wing, department and queue.
- **Charts and CSV.** A daily-average line of predicted against actual, a scatter of up to 500 points, a table, and a CSV download of that table.
- **Latency.** Median (p50), slowest 5% (p95) and rows per second for the real prediction path. On the Real tab this is timing only; accuracy comes from the stored backtest.
- **Drift and segments.** Population Stability Index per input (below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 large), tests on the target, and the error by segment (known or new wing, small or large queue, weekday or weekend). The **worst segment is always named**, and a segment is flagged when its error is more than 1.5 times the overall error.
- **Champion / challenger.** The current model and the candidate scored on the same rows (for random and simulated data the challenger folder is the first of OPD_CHALLENGER_DIR, OPD_SHADOW_DIR and the config's `serving.shadow_dir` that exists and holds a manifest.json, otherwise the sibling of the champion folder with "champion" replaced by "challenger", for example models/champion_v4 and models/challenger_v4, otherwise a 404), the difference with a day-block bootstrap interval, the promotion gate, and a keep or promote verdict in plain words. A retrain decision follows from the retrain policy.
- **Run IDs.** A short hash of the settings, the seed, the model version and the data. The same inputs give the same run ID and the same numbers.

## How to run it

```powershell
# Local development: the API and the web app
$env:OPD_AUTH_DISABLED = "1"          # local development ONLY: it opens the staff routes. Never set it anywhere else.
uvicorn app.api.main:app              # API on http://localhost:8000
cd app/frontend ; npm ci ; npm run dev   # web app on http://localhost:5173

# The whole stack: database, API and web app
copy .env.example .env                # fill it in (git-ignored)
docker compose up --build             # web http://localhost:8080, API http://localhost:8000
```

The lab routes, and so the hospital tabs, need the **staff key** (the same one as `/metrics`). Type it into the key field at the top of the hospital interface; it is kept in memory only and is gone when you reload. The API is configured with the SHA-256 of each valid key (`OPD_API_KEY_SHA256`); with none configured and without `OPD_AUTH_DISABLED=1` the lab answers 401.

## Lab API routes

All routes are under `/lab` and all need the staff key. Values beyond a bound are a 422.

| Route | Purpose |
|---|---|
| `GET /lab/config` | Controls, defaults, limits, labels and which reference files are available |
| `GET /lab/real` | The outputs panel on the out-of-time backtest |
| `POST /lab/random` | Generate from the eight controls, score, return the panel and warnings |
| `POST /lab/simulate` | Your hospital: history, forecast days, rolling, reveal, add or cut a doctor |
| `POST /lab/monitor` | Drift, segments, bootstrap, champion against challenger, retrain decision (source: real, random or simulate) |
| `POST /lab/monitor/report` | The monitor block of the same request as a JSON file |
| `POST /lab/csv` | The panel table of the Real or Random tab as CSV |

Limits (all in `config/lab.yaml`):

| Limit | Value | Meaning |
|---|---|---|
| `rows_max` | 1000 | Most visits on the Random tab (at least 50) |
| `sim_rows_max` | 600 | Simulate: patients a day times forecast days, every one is scored |
| `monitor_rows_max` | 300 | Monitoring: every row is scored by both models |
| `action_sample` | 60 | Simulate: most forecast rows re-scored with one doctor more and one fewer |
| `latency_sample` | 100 | Real tab: most backtest rows scored to time the model (the accuracy numbers never come from this scoring) |

Time per scored row depends on the profile and is declared under `timing` in `config/lab.yaml`: about **0.09 s on V3 and about 0.2 s on V4** (measured on a shared machine). `GET /lab/config` returns the value of the running profile as `timing: {seconds_per_predict, profile}`. On the V4 profile a 1000-row run can take 3 or more minutes.

The Simulate tab shows a rough time for a run: (forecast rows + 2 x the smaller of forecast rows and `action_sample`) x 0.09 s. The default run (7 days of 40 patients) is about 36 seconds.

## Reproducibility and isolation

- **Same seed, same result.** Generation is seeded. The same settings and seed give the same data, the same numbers and the same run ID. A run is recomputed from its settings; nothing is stored.
- **The lab never writes the production database.** It builds a second prediction pipeline on the same model folder with an in-memory store and a simulated clock, and calls the same predict and feedback code as the API. Prediction logs, outcomes and the online corrections of the live service are not touched. A test compares the production row counts before and after.
- **No leak from the future.** Features use only what is known at arrival, and cutting off later simulated rows leaves an earlier prediction unchanged. With Rolling on, day d learns only from days before d.

## What is synthetic and what is real history

| Where | Data |
|---|---|
| Real tab, reference rows of the Monitoring tab | The project's labelled history (`data/processed`, `results/benchmarks/benchmark_predictions.csv`). It is itself generated for the course project, so "real" here means "the project's own labelled history", not a hospital's live data. |
| Random tab, Simulate tab, the current rows of Monitoring | Generated by the lab. Every result carries the label "synthetic: describes the model under these settings, not real life", and real and synthetic rows are never mixed in one panel. |

## How the spec was adapted to a waiting-time model

The brief for this interface was a generic MLOps template. Where an item did not fit a model that predicts one patient's wait at arrival, it was changed:

- **No N-day-ahead forecast.** The model needs the queue now. The matching leak test is that features come only from fields known at arrival.
- **The forecast goes flat.** For a future day the queue is not known, so the Simulate tab uses the typical queue of the history together with the day's known staffing. The forecast is therefore flat and cannot see a surge or a new wing coming. With Rolling on, real outcomes are fed back day by day so the typical queue and the corrections adapt for the following days. The page explains this next to the chart.
- **The action is add or cut a doctor.** It re-predicts a sample of the forecast rows with one doctor more or fewer and shows the minutes saved or added and the expected share of patients over 60 minutes. The template's revenue and shows examples do not exist here. It is a what-if from the model, not a staffing plan.

## Known limits

- Scoring takes about **35 to 90 ms per row** through the real model path on V3 (about 160 to 200 ms on V4), so runs are capped (see the limits above) and the larger ones take about a minute on V3 and several minutes on V4.
- The models in models/champion_v4 and models/challenger_v4 are currently byte-identical copies of the V3 models (version 3.0.0), so lab numbers on the V4 profile describe those models run through the V4 serving profile.
- The hospital interface has **light mode only**.
- **There is no real hospital data** in this project. The lab shows how the model behaves under chosen settings; it does not say how any real clinic will behave. The simulated "reveal the truth" compares the model with the generator's own outcome.
- The Real tab is only as good as the project's own labelled history; it has no independent test.
- If the reference files are not in the image, the tabs say "not bundled" instead of failing, and the new-wing and evidence-strength splits count no earlier rows.

## Assumptions made

These were chosen as the recommended option; change any of them if you disagree.

1. The header appears in **both** interfaces, with chips matching each mode.
2. The hospital interface needs the **staff key**, because the lab routes are compute-heavy.
3. The Real tab shows the **out-of-time backtest**, not the deployed model scored on its own training rows.
4. "Hospital interface" means a **staff and MLOps view**, not a new prediction form.
5. Revenue and show examples from the template are replaced by waiting-time actions.

## In the container image

The API image carries the reference data the lab needs: the cleaned history in `/app/reference/processed` and the backtest predictions in `/app/results/benchmarks/`. The history is deliberately not under `/app/data`, because that folder is mounted over at run time (tmpfs in `docker-compose.v4.yml`, an empty volume in `k8s/`) and would hide it. `reference_dirs` in `config/lab.yaml` lists `data/processed` (a checkout) first and `reference/processed` (the image) second.
