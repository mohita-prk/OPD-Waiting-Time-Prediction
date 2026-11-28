# Cloud deployment (not done yet)

Nothing in this repository has been deployed to a cloud. The intended setup (planned; blocked on the team's accounts, see the status in the root README):

| Piece | Choice |
|---|---|
| API | Google Cloud Run, `asia-south1`, the image from `Dockerfile` |
| Database | Managed Postgres (Neon or Supabase, Mumbai region); set `DATABASE_URL` |
| Frontend | Static build of `app/frontend` on Cloudflare Pages, built with `VITE_API_URL` |
| Models and data | DVC remote on DagsHub; model folder shipped with the image or mounted |
| Experiments | DagsHub-hosted MLflow (`registry.tracking_uri` in `config/model.yaml`) |
| Jobs | Nightly drift check and retraining decision (`python -m opd.cli.drift --source database`) |

Needs from the team: a Google Cloud billing account, a database account, a DagsHub account (public
repo gives unlimited experiments), and repository secrets for CI.

## Local Kubernetes (Docker Desktop)

```
kubectl apply -f k8s/00-namespace.yaml
powershell -File deploy/make_k8s_secret.ps1          # creates opd-db-credentials and opd-api-keys (not in git)
kubectl apply -f k8s/
kubectl -n opd port-forward svc/opd-pulse-api 8000:80
```

`OPD_DB_PASSWORD` and `OPD_API_KEY` are read from the environment or generated (the key is printed once; only
its sha256 is stored). The failure experiments are in `deploy/k8s-tests/` (`python deploy/k8s-tests/run_experiments.py all`)
and write `results/k8s/<name>.json`.

## V4 container deployment

This section adds a V4 image and a separate Kubernetes namespace. The V3 demo in namespace `opd`, the image
`opd-pulse-api:3.0` and the files in `k8s/` and `docker-compose.yml` are unchanged. The V4 image was built, scanned, run with
Docker Compose and in namespace `opd-v4`; the measured results and every defect found are in
`results/ops/v4_container/` (`checks_evidence.txt`, `trivy_v4.txt`, `latency_container_v4.json`, `k8s/README.md`; read "Remaining limits" below before relying on it).

**Build the V4 image** (the build args pick the V4 model folders and the V4 profile; without them the image is V3):

```
docker build -t opd-pulse-api:4.0 --build-arg MODEL_DIR=models/champion_v4 --build-arg CHALLENGER_DIR=models/challenger_v4 --build-arg OPD_PROFILE=v4 .
```

The image contains `config/` (including `config/v4/`), `models/champion_v4`, `models/challenger_v4` and the one results file
the V4 configuration names, `results/v4/shrinkage_r.json` (a single frozen number r, not data). It does not contain
`results/v4/final`, the sealed data, the NHAMCS data (only the NHAMCS code and config files that every image carries) or `docs/`.
The `.dockerignore` rules were checked with a real build (`results/ops/v4_container/image_checks_v4.txt`).

**Apply the V4 overlay** (its own namespace, database and volumes; the files are in `k8s/v4/`):

```
kubectl apply -f k8s/v4/00-namespace.yaml               # namespace opd-v4, restricted Pod Security
powershell -File deploy/make_k8s_secret.ps1 -Namespace opd-v4   # opd-db-credentials and opd-api-keys in opd-v4 (not in git)
kubectl apply -k k8s/v4                                  # postgres (fresh volume), api (2 replicas), service, pdb
kubectl -n opd-v4 rollout status deploy/opd-pulse-api
kubectl -n opd-v4 port-forward svc/opd-pulse-api 8001:80
```

`kubectl apply -f k8s/` does not read `k8s/v4/` (no recursion), so the V3 apply is unaffected. On a brand-new database the two
API pods both create the tables at start. Table creation is serialised with a Postgres advisory lock
(`Store._create_tables`), so the second pod waits and finds the tables present; before this fix the slower pod could log
`UniqueViolation ... pg_type_typname_nsp_index` once and connect about 5 s later (proof: `results/ops/v4_container/schema_race_before_fix.txt`
and `schema_race_after_fix.txt`; the test is `tests/integration/test_postgres_schema_race.py`). The pods stay ready meanwhile
(readiness does not need the database).

**Settings that must be present in the V4 pod** (set in `k8s/v4/deployment.yaml`):

| Variable | Value | Why |
|---|---|---|
| `OPD_PROFILE` | `v4` | Selects `config/v4` (the V4 overlay). Without it the API silently runs the V3 configuration with the V4 model. |
| `OPD_MODEL_DIR` | `/app/models/champion_v4` | The live model folder. Used while no pointer file exists. |
| `OPD_ACTIVE_POINTER` | `/app/state/active.json` | The pointer that promotion and rollback write (writable volume). |
| `OPD_OUTBOX` | `/app/data/outbox.jsonl` | As in V3. |
| `OPD_ROLLBACK_LOG` | (optional) | Audit log path of `opd.cli.rollback`; default `results/ops/rollback_log.jsonl`, which is already a writable volume in the V4 pod. |

Writable paths (the root filesystem is read-only; every writable path is a volume in the V4 overlay):

| Path in the pod | Written by | Kubernetes | Compose (`docker-compose.v4.yml`) |
|---|---|---|---|
| `/tmp` | runtime temporary files | `emptyDir` `tmp` | tmpfs |
| `/app/data` | outbox (predictions waiting for the database) | `emptyDir` `data` | tmpfs, `uid=10001` |
| `/app/state` | model pointer `active.json` (`opd.registry.rollback`) | `emptyDir` `state` | tmpfs, `uid=10001` |
| `/app/results/ops` | `rollback_log.jsonl`, one line per swap, refusal or canary change | `emptyDir` `ops` | tmpfs, `uid=10001` |

A Docker tmpfs mount is root-owned and hides the image's `chown`, so in Compose the three folders carry `uid=10001,gid=10001`
(without it the outbox write failed with `PermissionError` and `/predict` returned 500 while the database was down).
Kubernetes `emptyDir` volumes are world-writable, so no such option is needed there.

**Promote and roll back inside a pod.** The pointer is per pod. Each of the two replicas must be changed on its own:

```
kubectl -n opd-v4 get pods -l app=opd-pulse-api                       # the pod names
kubectl -n opd-v4 exec <pod> -- python -m opd.cli.rollback --to models/<new_dir> --reason "why"   # promote a folder in the image
kubectl -n opd-v4 exec <pod> -- python -m opd.cli.rollback --to previous --reason "why"           # back to the model that was live
```

With no pointer file yet, the active model is the directory the API loads: `OPD_MODEL_DIR` if set, else `serving.model_dir`.
The first promotion records that directory (`/app/models/champion_v4` in the V4 pod) as `previous`, so `--to previous` returns
to it. (Before this was fixed the CLI ignored `OPD_MODEL_DIR` and recorded `models/champion`, which is not in the V4 image.)
The API picks up a new pointer within about 5 seconds. A swap is refused (exit code 2, nothing changes) if the target folder
does not load or is already active.

**Per-pod state, stated plainly.** The pointer and the audit log live in each pod's `emptyDir`:

- The two replicas can run different models (a promotion in one pod does not reach the other); nothing in the cluster keeps them in step.
- A pod restart or deletion returns that pod to `OPD_MODEL_DIR` and loses its pointer and its audit log.
- Cluster-wide rollback is therefore **redeploying the previous image tag** (`kubectl set image`, `kubectl rollout undo`), which
  replaces every pod. The per-pod CLI is for a drill or an emergency in one pod. No shared pointer store was built.

**Canary and shadow.** `OPD_CHALLENGER_DIR` (+ `OPD_CHALLENGER_MODE=canary|shadow`, `OPD_CANARY_PERCENT`) turn them on. The
challenger must have a different manifest version string from the champion; `models/champion_v4` and `models/challenger_v4`
both say `3.0.0`, so the pipeline refuses that pair ("challenger has the champion version") and no challenger runs. The V4 image
therefore ships with canary and shadow off. Both paths were run end to end with a throwaway copy of `champion_v4` carrying
another version string, mounted into the test container only (see the report).

**Database.** The V4 database is a new, empty PersistentVolumeClaim `opd-db-data` in namespace `opd-v4`. The tables are
created on first start. Never point the V4 `DATABASE_URL` at the V3 database: the V3 predictions and feedback are V3 data,
and the `3.0.0` version string in the V3 data does not tell V3 and V4 rows apart (V4 uses the same version string).

**Local V4 with Compose.** `docker-compose.v4.yml` is an override file; it does not work alone (`service "db" has neither an
image nor a build context`). Use both files (V3 compose file unchanged; database volume `opd-db-v4`, tmpfs for the writable paths):

```
docker compose -f docker-compose.yml -f docker-compose.v4.yml up --build -d db api
docker compose -f docker-compose.yml -f docker-compose.v4.yml down -v    # also deletes the V4 database volume
```

**The failure experiments against V4.** `deploy/k8s-tests/run_experiments.py` reads `OPD_K8S_NAMESPACE`, `OPD_K8S_IMAGE`,
`OPD_K8S_MANIFESTS` and `OPD_K8S_RESULTS_DIR` (defaults: the V3 demo and `results/k8s`), so a V4 run cannot overwrite the V3 results:

```
OPD_K8S_NAMESPACE=opd-v4 OPD_K8S_IMAGE=opd-pulse-api:4.0 OPD_K8S_MANIFESTS=k8s/v4 OPD_K8S_RESULTS_DIR=results/ops/v4_container/k8s \
  python deploy/k8s-tests/run_experiments.py all
OPD_K8S_NAMESPACE=opd-v4 OPD_K8S_MANIFESTS=k8s/v4 OPD_K8S_RESULTS_DIR=results/ops/v4_container/k8s python deploy/k8s-tests/summarize.py
```

**Remaining limits.** Single node. Per-pod pointer and audit log (above). The `3.0.0` version string is shared with V3, so a V4
pod must never share a database with V3. The online wing correction is an EWMA whose first outcome has weight 1 (`next_bias`: weight `max(lambda, 1/(n+1))`), capped at
+-60 minutes, so on an empty database one feedback of `0` minutes used to set that wing's correction to -60 and the next estimate
fell from 66.1 to 0.3 minutes. In the V4 profile only, the APPLIED correction is now `stored * n/(n+N0)` with `N0 = 10`
(`WING_BIAS_SHRINK_N0` in `src/opd/serving/pipeline.py`), so one outcome moves the median by at most 60/11 = 5.5 minutes. The stored
state and the V3 path are unchanged. This is a serving safeguard added after the container tests; it is not pre-registered and not part of the
final evaluation. The S4 unit offset is separate and unchanged: it still moves a unit's estimate after its first outcome (about
k = n r/(n r + 1) = 0.40 of the log residual at n = 1 and the frozen r), so the whole move after one wrong outcome can be larger than
5.5 minutes; see `results/ops/v4_container/` for the measured values. Use real outcomes, not test values, against a database that matters.
