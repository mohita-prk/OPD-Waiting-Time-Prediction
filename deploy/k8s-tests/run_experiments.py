"""Host-side runner for the Kubernetes failure experiments. Standard library only; talks to the cluster
through the `kubectl` binary on PATH.

    python deploy/k8s-tests/run_experiments.py rolling_restart
    python deploy/k8s-tests/run_experiments.py all

Each experiment writes <results dir>/<name>.json (default results/k8s). The file is assembled from the load generator's
own output line and from facts read back with kubectl; nothing is typed in by hand.

Prerequisites: the manifests applied, the secrets from deploy/make_k8s_secret.ps1 created, the API ready.

Settings (environment variables; the defaults are the V3 demo, so a plain run is unchanged):
  OPD_K8S_NAMESPACE    namespace of the deployment under test          default opd
  OPD_K8S_IMAGE        good image (also the load generator's image)    default opd-pulse-api:3.0
  OPD_K8S_MANIFESTS    manifest folder for the `kubectl diff` snapshot default k8s  (a folder with kustomization.yaml uses -k)
  OPD_K8S_RESULTS_DIR  where the JSON files are written                default results/k8s
The V4 run:  OPD_K8S_NAMESPACE=opd-v4 OPD_K8S_IMAGE=opd-pulse-api:4.0 OPD_K8S_MANIFESTS=k8s/v4              OPD_K8S_RESULTS_DIR=results/ops/v4_container/k8s python deploy/k8s-tests/run_experiments.py all
The parsing and assembly functions below are pure so they can be unit-tested without a cluster
(tests/e2e/test_k8s_harness.py).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def resolve_settings(env: dict | None = None) -> dict:
    """Namespace, image, manifest folder and results folder from OPD_K8S_* (empty or unset = the V3 default). Relative paths
    are relative to the repository root."""
    env = os.environ if env is None else env

    def get(name: str, default: str) -> str:
        return env.get(name) or default

    def path(name: str, default: str) -> Path:
        value = Path(get(name, default))
        return value if value.is_absolute() else REPO / value

    return {"namespace": get("OPD_K8S_NAMESPACE", "opd"), "image": get("OPD_K8S_IMAGE", "opd-pulse-api:3.0"),
            "manifests": path("OPD_K8S_MANIFESTS", "k8s"), "results": path("OPD_K8S_RESULTS_DIR", "results/k8s")}


SETTINGS = resolve_settings()
NAMESPACE = SETTINGS["namespace"]
API = "opd-pulse-api"
DB = "opd-db"
GOOD_IMAGE = SETTINGS["image"]
MANIFESTS = SETTINGS["manifests"]
BAD_IMAGE = "opd-pulse-api:does-not-exist"
LOADGEN_CONFIGMAP = "opd-loadgen"
LOADGEN_POD = "opd-loadgen"
LOADGEN_KEYS = ("ok", "failed", "errors_by_type", "started_utc", "ended_utc", "p50_ms", "max_ms")

RESULTS = SETTINGS["results"]


# ----------------------------------------------------------------------------- pure logic (tested)

def parse_loadgen_output(text: str) -> dict:
    """The load generator prints exactly one JSON line; take the last line that is a valid record."""
    for line in reversed([line.strip() for line in text.splitlines() if line.strip()]):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and all(key in record for key in LOADGEN_KEYS):
            return record
    raise ValueError("no load generator record found in output")


def failure_summary(load: dict) -> dict:
    """Counts derived only from the load generator record."""
    total = load["ok"] + load["failed"]
    return {
        "requests": total,
        "failed": load["failed"],
        "failed_pct": round(100 * load["failed"] / total, 2) if total else None,
        "errors_by_type": load["errors_by_type"],
        "error_types_sum_matches_failed": sum(load["errors_by_type"].values()) == load["failed"],
    }


def diff_facts(exit_code: int, output: str) -> dict:
    """`kubectl diff` exits 0 = no difference, 1 = differences, >1 = the diff itself failed."""
    return {"manifest_diff_empty": exit_code == 0, "manifest_diff_exit_code": exit_code,
            "manifest_diff_output": output}


def build_result(name: str, diff: dict, facts: dict, load: dict | None, started_utc: str, ended_utc: str) -> dict:
    result = {"experiment": name, "started_utc": started_utc, "ended_utc": ended_utc, **diff, "facts": facts}
    if load is not None:
        result["load"] = load
        result["summary"] = failure_summary(load)
    return result


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_count(output: str) -> int | None:
    """psql -tA prints a bare number for `select count(*)`."""
    text = output.strip()
    return int(text) if text.isdigit() else None


# ----------------------------------------------------------------------------- kubectl access

def kubectl(*args: str, stdin: str | None = None, timeout: float = 300) -> subprocess.CompletedProcess:
    return subprocess.run(["kubectl", *args], input=stdin, capture_output=True, text=True, timeout=timeout)


def kn(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return kubectl("-n", NAMESPACE, *args, **kwargs)


def must(proc: subprocess.CompletedProcess) -> str:
    if proc.returncode != 0:
        raise RuntimeError(f"kubectl failed ({proc.returncode}): {proc.args}\n{proc.stderr}")
    return proc.stdout


def pods_table(selector: str) -> list[str]:
    return [line for line in kn("get", "pods", "-l", f"app={selector}", "--no-headers").stdout.splitlines() if line]


def ready_replicas(deployment: str) -> int:
    out = kn("get", "deployment", deployment, "-o", "jsonpath={.status.readyReplicas}").stdout.strip()
    return int(out) if out.isdigit() else 0


def wait_ready_replicas(deployment: str, wanted: int, timeout_s: float = 240) -> float | None:
    """Seconds until `wanted` replicas are ready, or None if that did not happen in time."""
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if ready_replicas(deployment) >= wanted and not _terminating(deployment):
            return round(time.monotonic() - start, 1)
        time.sleep(1)
    return None


def _terminating(deployment: str) -> bool:
    return any("Terminating" in line for line in pods_table(deployment))


def wait_pods_gone(selector: str, timeout_s: float = 120) -> bool:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if not pods_table(selector):
            return True
        time.sleep(1)
    return False


def diff_args(manifests: Path) -> list[str]:
    """`kubectl diff` arguments for a manifest folder: `-k` when it holds a kustomization.yaml, else `-f`."""
    return ["diff", "-k" if (manifests / "kustomization.yaml").is_file() else "-f", str(manifests)]


def manifest_diff() -> dict:
    """Snapshot of `kubectl diff` of the manifest folder (default k8s/), taken BEFORE the experiment starts: a rollout restart adds a
    restartedAt annotation and `set image` changes the image, so a diff taken afterwards would differ by design."""
    proc = kubectl(*diff_args(MANIFESTS))
    return diff_facts(proc.returncode, proc.stdout + proc.stderr)


# ----------------------------------------------------------------------------- load generator pod

def loadgen_url() -> str:
    return f"http://{API}.{NAMESPACE}.svc/predict"


def loadgen_pod_manifest(duration_s: int, threads: int) -> dict:
    """A pod that satisfies the namespace's restricted profile and runs the mounted script."""
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": LOADGEN_POD, "namespace": NAMESPACE, "labels": {"app": LOADGEN_POD}},
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "securityContext": {"runAsNonRoot": True, "runAsUser": 10001, "seccompProfile": {"type": "RuntimeDefault"}},
            "containers": [{
                "name": "loadgen", "image": GOOD_IMAGE, "imagePullPolicy": "IfNotPresent",
                "command": ["python", "/loadgen/loadgen.py", "--url", loadgen_url(), "--threads", str(threads),
                            "--duration", str(duration_s)],
                "securityContext": {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
                                    "capabilities": {"drop": ["ALL"]}},
                "volumeMounts": [{"name": "script", "mountPath": "/loadgen"}],
            }],
            "volumes": [{"name": "script", "configMap": {"name": LOADGEN_CONFIGMAP}}],
        },
    }


def start_load(duration_s: int, threads: int = 4) -> None:
    kn("delete", "pod", LOADGEN_POD, "--ignore-not-found", "--wait=true")
    yaml = must(kn("create", "configmap", LOADGEN_CONFIGMAP, f"--from-file={HERE / 'loadgen.py'}",
                   "--dry-run=client", "-o", "yaml"))
    must(kn("apply", "-f", "-", stdin=yaml))
    must(kn("apply", "-f", "-", stdin=json.dumps(loadgen_pod_manifest(duration_s, threads))))


def finish_load(duration_s: int) -> dict:
    deadline = time.monotonic() + duration_s + 120
    while time.monotonic() < deadline:
        phase = kn("get", "pod", LOADGEN_POD, "-o", "jsonpath={.status.phase}").stdout.strip()
        if phase in ("Succeeded", "Failed"):
            break
        time.sleep(2)
    output = kn("logs", LOADGEN_POD).stdout
    kn("delete", "pod", LOADGEN_POD, "--ignore-not-found", "--wait=false")
    return parse_loadgen_output(output)


# ----------------------------------------------------------------------------- experiments
# Each returns (facts, load-or-None).

def rolling_restart() -> tuple[dict, dict | None]:
    duration = 90
    start_load(duration)
    time.sleep(10)
    must(kn("rollout", "restart", f"deployment/{API}"))
    status = kn("rollout", "status", f"deployment/{API}", "--timeout=180s")
    facts = {"rollout_exit_code": status.returncode, "rollout": status.stdout.strip(), "pods_after": pods_table(API)}
    return facts, finish_load(duration)


def bad_image_rollback() -> tuple[dict, dict | None]:
    duration = 120
    start_load(duration)
    time.sleep(10)
    must(kn("set", "image", f"deployment/{API}", f"api={BAD_IMAGE}"))
    time.sleep(45)
    stuck = kn("rollout", "status", f"deployment/{API}", "--timeout=5s")
    facts = {"bad_image": BAD_IMAGE, "pods_with_bad_image": pods_table(API),
             "rollout_status_while_bad_exit_code": stuck.returncode}
    must(kn("rollout", "undo", f"deployment/{API}"))
    done = kn("rollout", "status", f"deployment/{API}", "--timeout=180s")
    facts.update({"undo_rollout_exit_code": done.returncode, "undo_rollout": done.stdout.strip(),
                  "image_after_undo": kn("get", "deployment", API, "-o",
                                         "jsonpath={.spec.template.spec.containers[0].image}").stdout.strip(),
                  "pods_after": pods_table(API)})
    return facts, finish_load(duration)


def database_outage() -> tuple[dict, dict | None]:
    duration = 110
    start_load(duration)
    time.sleep(10)
    must(kn("scale", f"deployment/{DB}", "--replicas=0"))
    time.sleep(60)
    facts = {"outage_seconds": 60, "pods_db_down": pods_table(API), "db_pods_during_outage": pods_table(DB)}
    must(kn("scale", f"deployment/{DB}", "--replicas=1"))
    facts["seconds_from_db_start_until_db_ready"] = wait_ready_replicas(DB, 1)
    facts["seconds_from_db_start_until_all_api_pods_ready"] = wait_ready_replicas(API, 2)
    facts["pods_after_db_back"] = pods_table(API)
    return facts, finish_load(duration)


def cold_start_without_database() -> tuple[dict, dict | None]:
    must(kn("scale", f"deployment/{DB}", "--replicas=0"))
    facts = {"db_pods_gone": wait_pods_gone(DB)}
    began = time.monotonic()
    must(kn("rollout", "restart", f"deployment/{API}"))
    status = kn("rollout", "status", f"deployment/{API}", "--timeout=90s")
    facts.update({"rollout_without_db_exit_code": status.returncode,
                  "seconds_restart_until_rollout_done_without_db": round(time.monotonic() - began, 1),
                  "pods_without_db": pods_table(API)})
    must(kn("scale", f"deployment/{DB}", "--replicas=1"))
    facts["seconds_from_db_start_until_db_ready"] = wait_ready_replicas(DB, 1)
    facts["seconds_from_db_start_until_all_api_pods_ready"] = wait_ready_replicas(API, 2)
    facts["pods_after_db_back"] = pods_table(API)
    return facts, None


def _prediction_rows() -> tuple[int | None, str]:
    proc = kn("exec", f"deployment/{DB}", "--", "psql", "-U", "opd", "-d", "opd", "-tAc",
              "select count(*) from prediction_log")
    return parse_count(proc.stdout), (proc.stderr.strip() if proc.returncode else "")


def db_restart_persistence() -> tuple[dict, dict | None]:
    before, before_error = _prediction_rows()
    old_pod = kn("get", "pod", "-l", f"app={DB}", "-o", "jsonpath={.items[0].metadata.name}").stdout.strip()
    must(kn("delete", "pod", old_pod))
    kn("rollout", "status", f"deployment/{DB}", "--timeout=180s")
    after, after_error = None, ""
    for _ in range(30):                       # postgres may need a few seconds after the pod is "ready"
        after, after_error = _prediction_rows()
        if after is not None:
            break
        time.sleep(2)
    new_pod = kn("get", "pod", "-l", f"app={DB}", "-o", "jsonpath={.items[0].metadata.name}").stdout.strip()
    facts = {"rows_before": before, "rows_after": after, "deleted_pod": old_pod, "new_pod": new_pod,
             "rows_preserved": None if before is None or after is None else after >= before,
             "errors": [e for e in (before_error, after_error) if e]}
    return facts, None


EXPERIMENTS = {
    "rolling_restart": rolling_restart,
    "bad_image_rollback": bad_image_rollback,
    "database_outage": database_outage,
    "cold_start_without_database": cold_start_without_database,
    "db_restart_persistence": db_restart_persistence,
}


def run_experiment(name: str, out_dir: Path = RESULTS) -> dict:
    diff = manifest_diff()                    # snapshot BEFORE anything changes (see manifest_diff)
    started = utc_now()
    facts, load = EXPERIMENTS[name]()
    result = build_result(name, diff, facts, load, started, utc_now())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    args = parser.parse_args(argv)
    for name in (EXPERIMENTS if args.experiment == "all" else [args.experiment]):
        result = run_experiment(name)
        print(f"{name}: manifest_diff_empty={result['manifest_diff_empty']} "
              f"{result.get('summary', {}).get('failed', '-')} failed -> {RESULTS / (name + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
