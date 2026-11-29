# OPD Pulse

Waiting-time prediction for the outpatient department (OPD) of a fictional Guwahati district hospital.
Course SCSE3040, group G118, problem MP224.

> **Synthetic data.** Everything here runs on synthetic data. Nothing is a claim about a real hospital, and the
> estimates must not be used for clinical or operational decisions. See `docs/MODEL_CARD.md` and `docs/DATASHEET.md`.

The system returns, for a patient who has just arrived, a **headline estimate, an 80% range and a plain-language
explanation**, learns from the real waits staff report back, and is monitored for drift.

## What the results say (details, tables and confidence intervals: [results/README.md](results/README.md))

- The **80% range is the part that works**: with the adaptive step it covers about four waits in five on the real final month, where the earlier v2 range was too wide.
- The **point estimate is not shown to beat the old gradient-boosting model.** On the real final month the difference is not detectable; the original v2 as shipped was measurably worse. On untouched generated months with a new regime the chosen model was worse than both the old model and a plain scaled Ridge, and one pre-registered criterion failed.
- There is **no independent real test**: every labelled month had influenced a decision. The evaluation rules and the order in which months were read are recorded in `docs/EVALUATION_PROTOCOL.md` and `results/evaluation/ledger.json`.

## How it works

```
request -> cleaning -> features -> linear baseline + quantile GBM (p10, p50, p90)
        -> per-wing online correction -> conformal range (adaptive step) -> headline estimate
        -> explanation (minutes per input group) -> log -> /feedback closes the loop
```

| Layer | What it does | Code |
|---|---|---|
| Cleaning and validation | One set of rules for training data and requests: unit slips, placeholders, stuck sensors, duplicates; ranges and categories | `src/opd/data/` |
| Baseline | Linear model (sign-guarded) that keeps growing beyond the queue sizes seen in training | `src/opd/models/linear_baseline.py` |
| Correction | Three gradient-boosted quantile models on the baseline's residual, monotone in patients and doctors | `src/opd/models/hybrid.py` |
| Calibration | Conformal range on a rolling window with an adaptive step (Gibbs and Candes 2021); per-wing correction from real waits | `src/opd/calibration/` |
| Explanation | Exact Shapley split of the estimate into minutes per input group | `src/opd/explain/` |
| Evaluation | Rolling monthly backtest, pre-registered protocol, confidence intervals, promotion gate, one-time final test | `src/opd/evaluation/`, `src/opd/cli/select.py`, `final_test.py` |
| Monitoring | Drift tests with a multiple-testing correction, live accuracy, retraining policy, silent challenger | `src/opd/monitoring/`, `src/opd/serving/` |
| API and UI | FastAPI that keeps predicting without its database; React front end | `app/` |

## Two interfaces

The web app opens on a landing screen with two cards:

- **User interface** (`/user`): fill in one visit and get the estimated wait, the 80% range, what drives it and any warnings.
- **Hospital interface** (`/hospital/real`): a staff and MLOps view with five tabs (Real data, Random data, Simulate my hospital, Monitoring, How it works). Every tab shows the same outputs: regression and classification metrics, sure/unsure/wrong, worst misses, charts and CSV, latency, drift and segments, champion against challenger, and run IDs.

Both show a header listing the outputs you get. The hospital interface calls the staff-only `/lab` routes, so it needs the staff key (or `OPD_AUTH_DISABLED=1` for local development), and it never writes to the production database. Real data means the project's own labelled history; everything else is synthetic.
Full guide, route table, limits and known limits: [docs/HOSPITAL_INTERFACE.md](docs/HOSPITAL_INTERFACE.md).

## Run it

```powershell
# Python 3.12. Windows development uses requirements.txt; CI and the image use the hash-locked files in requirements/.
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest                                    # add --cov=src/opd --cov=app --cov-branch for coverage

dvc config --local core.no_scm true                 # only if this folder is not a git repository
dvc repro                                           # prepare, eda, synthesize, backtests, train, benchmark, drift

$env:OPD_AUTH_DISABLED = "1"                        # local development only: staff endpoints are otherwise closed
uvicorn app.api.main:app                            # API on :8000
cd app/frontend ; npm ci ; npm run dev              # UI on :5173

copy .env.example .env                              # then fill it in (git-ignored)
docker compose up --build                           # db, api, web
```

Kubernetes: `kubectl apply -f k8s/00-namespace.yaml`, then `deploy/make_k8s_secret.ps1`, then `kubectl apply -f k8s/`.
Secrets are never in the manifests. See `deploy/README.md` and `results/k8s/README.md`.

The evaluation commands **write to an append-only ledger and are meant to be run once**: `python -m opd.cli.select`
freezes the choice, and `python -m opd.cli.final_test --month 8` refuses to run twice (exit code 3) or after any frozen
file changed (exit code 2). They are deliberately not DVC stages.

### API

| Endpoint | Purpose | Access |
|---|---|---|
| `POST /predict` | `estimate`, `range`, `drivers`, `model_version`, `warnings`, `request_id`. Works without the database (the warning says so) | public |
| `POST /feedback` | The real wait for a `request_id`; updates the wing correction and the calibration | `X-API-Key` |
| `GET /health`, `GET /ready` | Liveness; readiness (a model is loaded; the body reports the database as ok or unavailable) | public |
| `GET /metrics`, `/shadow`, `/model` | Live accuracy; champion vs challenger; what is deployed | `X-API-Key` |

Only the SHA-256 of each valid key is configured (`OPD_API_KEY_SHA256`); with none configured the staff endpoints stay
closed. `/docs` is off unless `OPD_ENABLE_DOCS=1`. Requests that cannot be logged to the database wait in a local
outbox and are replayed when it returns.

A model is a folder (`models/champion/`: model, fallback, calibration set, `manifest.json` with hashes and the library
versions it was built with). The folders are copied into the image, so **shipping a new model requires an image rebuild**.
A model built with another scikit-learn version is refused at load time.


## Status

Built and tested locally: the test suite with coverage, a real Postgres integration run, `dvc repro`, container
build with a hash-locked install, an image vulnerability scan and SBOM, and failure experiments on a single-node
Kubernetes cluster (`results/README.md` has the numbers).

