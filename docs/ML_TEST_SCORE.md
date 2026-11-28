# ML Test Score self-assessment

Source of the rubric: Breck et al., "The ML Test Score: A Rubric for ML Production Readiness and Technical Debt
Reduction" (Google), 28 tests in four groups of seven (https://storage.googleapis.com/gweb-research2023-media/pubtools/4156.pdf,
read for the item names and the scoring rule). Scoring as the paper defines it: **0.5 point if the check is run manually, 1 point if it is
automated; add the points inside each group; the final score is the lowest of the four group scores.**

This is the project team's own assessment of a **Synthetic data** demo, made from files that exist in the repository. It is not an external audit.
Where the evidence is thin the score is 0 or 0.5 and the gap is named. The paper's wording for how to read a total is not quoted here because it was not verified.

| # | Test (paper's item) | Evidence in this repository | Points |
|---|---|---|---|
| D1 | Feature expectations are captured in a schema | `src/opd/data/schema.py` (ranges, categories), `validate_frame`, request schema in `app/api/schemas.py`; `tests/data/test_validation.py` | 1 |
| D2 | All features are beneficial | The calendar features were ablated and dropped (`results/benchmarks/train_report.json`, `choose_calendar`). No systematic review of the other features | 0.5 |
| D3 | No feature's cost is too much | Not assessed (a handful of cheap inputs; no per-feature cost measurement) | 0 |
| D4 | Features adhere to meta-level requirements | The leakage table (which columns are known at request time) in `results/eda/eda.md`; produced by a script, checked by eye | 0.5 |
| D5 | The data pipeline has appropriate privacy controls | No personal data exists (synthetic); the log allow-list is tested in `tests/api/test_logging.py` | 0.5 |
| D6 | New features can be added quickly and tested | Feature code is one module with tests (`src/opd/features`, `tests/features`); not measured as a process | 0.5 |
| D7 | All input feature code is tested | `tests/features`, `tests/data` (cleaning rules, each fault injected and found) | 1 |
| M1 | Model specs are reviewed and in version control | The project folder has no Git history, by the owner's instruction, so there is no review trail yet | 0 |
| M2 | Offline and online metrics correlate | One live replay through the real API (`opd.cli.simulate`) beside the backtest; no production traffic | 0.5 |
| M3 | All hyperparameters have been tuned | A grid on the tuning months only (`tune_hybrid`, `results/benchmarks/train_report.json`) | 1 |
| M4 | The impact of model staleness is known | The rolling monthly backtest shows the July surge, and refit vs no-refit was compared (`results/evaluation/selection.json`); manual reading | 0.5 |
| M5 | A simpler model is not better | Naive baselines, a scaled Ridge and HGB are scored on every comparison with confidence intervals (`opd.cli.select`, `final_test`). **On the Synthetic untouched months the simpler Ridge was better than the chosen model** (`results/evaluation/final_test_synthetic.md`): the test exists and it found a real problem | 1 |
| M6 | Model quality is good on important data slices | Per-wing and per-department tables with n and an "insufficient evidence" note (`results/evaluation/final_test.md`) | 1 |
| M7 | The model is tested for considerations of inclusion | None: the data has no personal attributes, and no fairness claim is made | 0 |
| I1 | Training is reproducible | `tests/models/test_ml_rubric.py::test_training_is_reproducible`; a second `dvc repro` changes nothing (`results/logs/dvc_second_repro_push_status.txt`) | 1 |
| I2 | Model specs are unit tested | `tests/models` (monotonicity, quantile ordering, sign guard, fallback) | 1 |
| I3 | The full ML pipeline is integration tested | `tests/e2e/test_pipeline_stages.py` and the DVC pipeline (`dvc.yaml`, `results/logs/dvc_repro.txt`) | 1 |
| I4 | Model quality is validated before serving | The promotion gate with a confidence-interval check (`src/opd/evaluation/gates.py`), run by `train` and `benchmark` with a non-zero exit on failure | 1 |
| I5 | The model is debuggable | Per-request explanation (`src/opd/explain`), request ids in every log line; no step-through tooling | 0.5 |
| I6 | Models are tested via a canary before serving | A silent challenger (shadow) runs beside the champion; CI loads the model inside the built image. No canary traffic split | 0.5 |
| I7 | Models can be quickly and safely rolled back | A bad release was rolled back under load with no failed request (`results/k8s/bad_image_rollback.json`); scripted in `deploy/k8s-tests`, not run in CI | 0.5 |
| Mo1 | Dependency changes result in notification | `.github/dependabot.yml` is configured; it has never run because the repository is not on GitHub yet | 0 |
| Mo2 | Data invariants hold in training and serving inputs | The same cleaning and validation run in training and in the API; drift tests with a multiple-testing correction (`src/opd/monitoring`, `tests/monitoring`) | 1 |
| Mo3 | Training and serving compute the same features | `tests/serving/test_parity.py`: the API equals the offline pipeline within 0.01 minutes (Google Rules of ML #37) | 1 |
| Mo4 | Models are not too stale | Drift and live-coverage checks feed a retraining policy (`src/opd/monitoring/retrain_policy.py`); no scheduled job runs it (needs a cloud account) | 0.5 |
| Mo5 | Models are numerically stable | `tests/models/test_ml_rubric.py::test_extreme_inputs_give_finite_ordered_answers` and the quantile-ordering property test | 1 |
| Mo6 | No dramatic compute regressions | `results/benchmarks/latency_ab.md` compares the old and new code side by side; manual, not in CI | 0.5 |
| Mo7 | Prediction quality has not regressed on served data | `/metrics` and the live-coverage rule in the retrain policy; no scheduled evaluation of served traffic | 0.5 |

## Scores

| Group | Points (of 7) |
|---|---|
| Data tests (D1-D7) | 4.0 |
| Model tests (M1-M7) | 4.0 |
| ML infrastructure tests (I1-I7) | 5.5 |
| Monitoring tests (Mo1-Mo7) | 4.5 |
| **Final score (the lowest group)** | **4.0** |

## What would raise it most

1. Put the code in a reviewed repository (M1) and let Dependabot run (Mo1): 1.5 points between them, but both need the user's GitHub.
2. Add a scheduled monitoring job for drift, staleness and served quality (Mo4, Mo7): needs a cloud account.
3. Automate the rollback and cold-start experiments in CI (I7): needs a CI runner with a cluster.
4. Review the features systematically (D2, D3) and add an inclusion check (M7): only meaningful with real data.
