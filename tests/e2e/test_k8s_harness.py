"""The Kubernetes experiment harness (deploy/k8s-tests): parsing and result assembly, no cluster needed."""

import ast
import importlib.util
import json
import sys

import pytest

from opd.config import project_root

HARNESS_DIR = project_root() / "deploy" / "k8s-tests"


def load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, HARNESS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return load_module("run_experiments")


@pytest.fixture(scope="module")
def loadgen():
    return load_module("loadgen")


CANNED = {"ok": 1000, "failed": 50, "errors_by_type": {"URLError": 30, "HTTP 503": 20},
          "started_utc": "2026-11-27T10:00:00+00:00", "ended_utc": "2026-11-27T10:01:30+00:00",
          "p50_ms": 120, "max_ms": 900}


def test_parser_takes_the_load_generator_line_even_with_other_output_around_it(runner):
    text = "starting\n" + json.dumps(CANNED) + "\n"
    assert runner.parse_loadgen_output(text) == CANNED


def test_parser_rejects_output_without_a_complete_record(runner):
    with pytest.raises(ValueError):
        runner.parse_loadgen_output("Error from server\n{\"ok\": 1}\n")


def test_failure_counts_are_computed_from_the_record(runner):
    summary = runner.failure_summary(CANNED)
    assert summary["requests"] == 1050 and summary["failed"] == 50
    assert summary["failed_pct"] == 4.76
    assert summary["error_types_sum_matches_failed"] is True
    inconsistent = {**CANNED, "errors_by_type": {"URLError": 1}}
    assert runner.failure_summary(inconsistent)["error_types_sum_matches_failed"] is False
    assert runner.failure_summary({**CANNED, "ok": 0, "failed": 0, "errors_by_type": {}})["failed_pct"] is None


def test_result_json_contains_the_diff_snapshot_the_facts_and_the_load(runner):
    diff = runner.diff_facts(0, "")
    result = runner.build_result("rolling_restart", diff, {"rollout_exit_code": 0}, CANNED,
                                 "2026-11-27T09:59:00+00:00", "2026-11-27T10:02:00+00:00")
    assert result["experiment"] == "rolling_restart"
    assert result["manifest_diff_empty"] is True and result["manifest_diff_exit_code"] == 0
    assert result["load"] == CANNED and result["summary"]["failed"] == 50
    assert result["facts"] == {"rollout_exit_code": 0}
    json.dumps(result)                                       # serialisable as written to results/k8s


def test_manifest_diff_is_empty_only_for_exit_code_zero(runner):
    assert runner.diff_facts(0, "")["manifest_diff_empty"] is True
    changed = runner.diff_facts(1, "+ replicas: 3")
    assert changed["manifest_diff_empty"] is False and changed["manifest_diff_output"] == "+ replicas: 3"
    assert runner.diff_facts(2, "error")["manifest_diff_empty"] is False        # the diff itself failed


def test_result_without_load_has_no_summary(runner):
    result = runner.build_result("db_restart_persistence", runner.diff_facts(1, "x"), {"rows_before": 5},
                                 None, "a", "b")
    assert "load" not in result and "summary" not in result


def test_row_count_parser(runner):
    assert runner.parse_count(" 42\n") == 42
    assert runner.parse_count("ERROR: relation does not exist") is None


def test_loadgen_summary_counts_failures_by_type_and_percentiles(loadgen):
    from datetime import datetime, timezone
    start = datetime(2026, 11, 27, tzinfo=timezone.utc)
    results = [(True, 10.0, None), (True, 30.0, None), (True, 20.0, None),
               (False, 5.0, "URLError"), (False, 6.0, "HTTP 503"), (False, 7.0, "URLError")]
    summary = loadgen.summarise(results, start, start)
    assert summary["ok"] == 3 and summary["failed"] == 3
    assert summary["errors_by_type"] == {"URLError": 2, "HTTP 503": 1}
    assert summary["p50_ms"] == 20 and summary["max_ms"] == 30
    assert set(summary) == {"ok", "failed", "errors_by_type", "started_utc", "ended_utc", "p50_ms", "max_ms"}


def test_loadgen_pod_is_restricted_and_mounts_the_script_from_a_configmap(runner):
    pod = runner.loadgen_pod_manifest(60, 4)
    container = pod["spec"]["containers"][0]
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["image"] == "opd-pulse-api:3.0"
    assert pod["spec"]["volumes"][0]["configMap"]["name"] == "opd-loadgen"
    assert pod["spec"]["securityContext"]["runAsNonRoot"] is True


def test_harness_files_exist_and_use_only_the_standard_library():
    for name in ("loadgen.py", "run_experiments.py"):
        tree = ast.parse((HARNESS_DIR / name).read_text(encoding="utf-8"))
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert imported <= set(sys.stdlib_module_names), (name, imported - set(sys.stdlib_module_names))


# ------------------------------------------------------------------------------------ OPD_K8S_* settings (V4 run)
def test_defaults_are_the_v3_demo(runner):
    settings = runner.resolve_settings({})
    assert settings["namespace"] == "opd" and settings["image"] == "opd-pulse-api:3.0"
    assert settings["manifests"] == runner.REPO / "k8s" and settings["results"] == runner.REPO / "results" / "k8s"
    assert runner.resolve_settings({"OPD_K8S_NAMESPACE": "", "OPD_K8S_IMAGE": ""}) == settings      # empty = default
    assert runner.NAMESPACE == "opd" and runner.GOOD_IMAGE == "opd-pulse-api:3.0"        # module defaults (no env in the suite)


def test_environment_overrides_for_a_v4_run(runner, tmp_path):
    settings = runner.resolve_settings({"OPD_K8S_NAMESPACE": "opd-v4", "OPD_K8S_IMAGE": "opd-pulse-api:4.0",
                                        "OPD_K8S_MANIFESTS": "k8s/v4",
                                        "OPD_K8S_RESULTS_DIR": str(tmp_path / "out")})
    assert settings == {"namespace": "opd-v4", "image": "opd-pulse-api:4.0", "manifests": runner.REPO / "k8s" / "v4",
                        "results": tmp_path / "out"}                                    # relative -> repo, absolute kept
    assert runner.resolve_settings({"OPD_K8S_RESULTS_DIR": "results/ops/x"})["results"] == runner.REPO / "results/ops/x"


def test_loadgen_pod_follows_the_namespace_and_image(runner, monkeypatch):
    monkeypatch.setattr(runner, "NAMESPACE", "opd-v4")
    monkeypatch.setattr(runner, "GOOD_IMAGE", "opd-pulse-api:4.0")
    pod = runner.loadgen_pod_manifest(60, 2)
    assert pod["metadata"]["namespace"] == "opd-v4" and pod["spec"]["containers"][0]["image"] == "opd-pulse-api:4.0"
    command = pod["spec"]["containers"][0]["command"]
    assert command[command.index("--url") + 1] == "http://opd-pulse-api.opd-v4.svc/predict"


def test_v3_loadgen_url_is_the_loadgen_default(runner, loadgen):
    assert runner.loadgen_url() == loadgen.DEFAULT_URL


def test_diff_uses_kustomize_only_for_a_folder_that_has_a_kustomization(runner, tmp_path):
    assert runner.diff_args(runner.REPO / "k8s") == ["diff", "-f", str(runner.REPO / "k8s")]
    assert runner.diff_args(runner.REPO / "k8s" / "v4")[:2] == ["diff", "-k"]
    (tmp_path / "kustomization.yaml").write_text("resources: []\n", encoding="utf-8")
    assert runner.diff_args(tmp_path) == ["diff", "-k", str(tmp_path)]


def test_run_experiment_writes_into_the_results_dir_it_is_given(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "manifest_diff", lambda: runner.diff_facts(0, ""))
    monkeypatch.setitem(runner.EXPERIMENTS, "db_restart_persistence", lambda: ({"rows_before": 1}, None))
    runner.run_experiment("db_restart_persistence", tmp_path / "out")
    assert (tmp_path / "out" / "db_restart_persistence.json").is_file()


def test_summarize_reproduces_the_v3_readme_and_writes_to_the_chosen_folder(tmp_path, monkeypatch):
    summarize = load_module("summarize")
    v3 = project_root() / "results" / "k8s"
    if not (v3 / "rolling_restart.json").is_file():
        pytest.skip("no V3 results in this checkout")
    for source in v3.glob("*.json"):
        (tmp_path / source.name).write_bytes(source.read_bytes())
    monkeypatch.setattr(summarize, "RESULTS", tmp_path)
    summarize.main()
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == (v3 / "README.md").read_text(encoding="utf-8")
    monkeypatch.setattr(summarize, "NAMESPACE", "opd-v4")
    monkeypatch.setattr(summarize, "MANIFESTS", "k8s/v4")
    summarize.main()
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "namespace `opd-v4`" in text and "`kubectl diff -k k8s/v4/`" in text


def test_summarize_names_the_not_ready_pod_as_the_stuck_one():
    summarize = load_module("summarize")
    lines = ["opd-pulse-api-a   1/1   Running            0   2m", "opd-pulse-api-b   1/1   Running   0   2m",
             "opd-pulse-api-c   0/1   ImagePullBackOff   0   51s"]
    assert summarize.stuck_status(lines) == "ImagePullBackOff"
    assert summarize.stuck_status(lines[:2]) == "Running"                 # nothing is stuck: falls back to the first pod
