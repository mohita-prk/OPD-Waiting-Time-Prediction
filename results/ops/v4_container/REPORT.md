# V4 container evaluation (Docker Compose and single-node Kubernetes)

Date: 2026-11-28. Everything here ran on one Windows machine with Docker Desktop. The evidence files named below are in
this folder. Nothing here describes an Indian outpatient clinic; the model is trained on synthetic clinic data.

## What was tested

- Image `opd-pulse-api:4.0` built from the V4 code and model folder `models/champion_v4` (profile v4).
- Docker Compose override `docker-compose.v4.yml` with a fresh database volume.
- Kubernetes overlay `k8s/v4/` in namespace `opd-v4`, with its own database. The V3 demo in namespace `opd` was not
  touched (same 3 pods, same ages, same restart counts, image `opd-pulse-api:3.0` unchanged before and after).

## First round (before the fixes)

| Check | Result |
|---|---|
| Image build, non-root user (uid 10001), V4 model and config present, no NHAMCS data or final results inside | PASS |
| Default build without arguments is V3-equivalent | PASS (tag deleted afterwards) |
| Trivy 0.76.2 (with `--timeout 30m`) | 0 vulnerabilities, no secrets, exit 0; SBOM 123 components |
| Compose: V4 outputs, `/monitor`, feedback rules, database-down outbox and replay, rollback with audit lines, canary and shadow (with a throwaway challenger under another version string) | PASS after fix 1 below |
| Kubernetes: restricted pods without write errors; five load experiments | 0 failed requests in all five |
| Kubernetes V4 checks: state in the database, pod delete, writable pointer with promote and rollback, `/monitor`, both replicas serve | PASS |
| Latency, one client, database up, V4 against V3 | 53.5 ms against 64.7 ms (not a controlled benchmark) |
| Latency, 8 clients | 716 ms against 702 ms |
| Memory | 152 MiB against 155 MiB |

## Defects found and fixed

1. **Compose temp folders were owned by root**, so `/predict` returned 500 (PermissionError on the outbox) while the
   database was down. Fixed with uid/gid 10001 on the tmpfs mounts, plus a test.
2. **Schema-creation race on a fresh database with two replicas** (UniqueViolation, self-healed after about 5 s).
   Fixed in `src/opd/serving/store.py` with a Postgres advisory lock around table creation (SQLite unchanged).
   Proof: the new test `tests/integration/test_postgres_schema_race.py` (8 simultaneous `Store()` on 20 fresh
   databases) failed before the fix with 140 UniqueViolation errors (`schema_race_before_fix.txt`) and passed after
   (`schema_race_after_fix.txt`). In the cluster, deleting the database and its volume and scaling the API from 0 to 2
   gave two ready pods in the same second, 0 restarts, 0 duplicate-object lines in the logs
   (`race_fresh_db_k8s*.txt`).
3. **One feedback of 0 minutes collapsed the next estimate** (per-wing correction went to its cap of -60). Fixed for the
   wing part only, in the V4 profile: the applied wing correction is `stored * n/(n+10)` (`WING_BIAS_SHRINK_N0` in
   `pipeline.py`). One outcome now moves the estimate by at most about 5.45 minutes through this path. Stored state and
   the V3 path are unchanged. This is a serving safeguard added after these tests; it is NOT pre-registered and is not
   part of the final evaluation (the evaluation code does not use the serving wing correction).
4. Minor: `summarize.py` named the wrong pod as stuck; `.dockerignore` did not exclude `*.egg-info`. Both fixed.

## After the fixes

- Image rebuilt under the same tag: id `665ffee9...cb4b76`. Trivy again 0 findings, exit 0.
- `kubectl rollout restart` in `opd-v4`: both pods run the new image and are ready; `/predict` returns V4 outputs.
- The five experiments rerun into `k8s_after_fix/`:

  | Experiment | Result |
  |---|---|
  | Rolling restart under load | 2,022 ok, 0 failed |
  | Bad image, then rollback, under load | 2,031 ok, 0 failed |
  | Database stopped under load | 1,730 ok, 0 failed |
  | API restarted with the database absent | pods ready 8.8 s after the database returned |
  | Database pod deleted | 5,783 rows before and after |

- Full suite against a throwaway Postgres: 977 passed, 0 failed, branch coverage 87.64% (floor 76%). `ruff` clean.
- Frozen-tree hash and `ledger.json` unchanged; no ledger events written; model folders unchanged.

## Open items

1. **The unit offset still collapses the estimate after one outcome.** On the rebuilt image in Docker with a fresh
   database, one feedback of 0 minutes took the estimate from 68.4 to 11.1 minutes (-57.3): -5.45 from the wing
   correction and -49.76 from the unit offset (weight 0.40 at one outcome with the frozen ratio 0.6547). The unit
   offset is part of the evaluated design and was left unchanged. Options: accept it and rely on monitoring; cap or
   shrink the served offset by the number of outcomes (a further unevaluated safeguard).
2. **Check (b) was not run on Kubernetes**: the cluster key is stored only as a hash and the permission system refused
   to read the secret. The same scenario ran in Docker (`zero_feedback_scenario_container.txt`). To run it on the
   cluster: `OPD_BASE_URL=http://127.0.0.1:8001 OPD_API_KEY=<key> python zero_feedback_scenario.py "Old Wing" Cardiology 65`.
3. **Single node.** Nothing here shows node failure, autoscaling or multi-zone behaviour.
4. **Rollback pointer and audit log are per pod** (emptyDir). Replicas can diverge, and a pod restart returns to
   `OPD_MODEL_DIR`. Cluster-wide rollback means redeploying the previous image tag.
5. **Same version string `3.0.0`** in V3 and V4 manifests: a V4 pod must never share a database with V3. Canary and
   shadow are off in the shipped image because champion_v4 and challenger_v4 have the same version; they were tested
   only with a throwaway copy under another version string.
6. **Feedback was only tested with 0 minutes**; a real wait longer than about 65 s was not exercised.
7. The V4 final results (`results/v4/final`) do not depend on any of these serving changes.
