"""Active-model pointer, atomic swap, rollback CLI, audit log, pipeline reload and automatic rollback (plan S6)."""

import json
import os
from datetime import UTC, datetime, timedelta

import pytest
from ops_helpers import REQUEST, copy_model_dir

from opd.cli import rollback as rollback_cli
from opd.config import load_config
from opd.registry import rollback
from opd.registry.rollback import Pointer, RollbackError
from opd.serving.pipeline import ServingPipeline
from opd.serving.store import Store


@pytest.fixture()
def dirs(deployed_model, tmp_path):
    """Two loadable model directories with different versions, and a place for the pointer and the audit log."""
    a = copy_model_dir(deployed_model / "champion", tmp_path / "model_a", "ver-a")
    b = copy_model_dir(deployed_model / "challenger", tmp_path / "model_b", "ver-b")
    return a, b, tmp_path / "active.json", tmp_path / "ops" / "rollback_log.jsonl"


def audit_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def seed_pointer(pointer_file, active, previous):
    rollback.write_pointer_atomic(pointer_file, Pointer(active=str(active), previous=str(previous) if previous else None))


# ----------------------------------------------------------------------------------------------- pointer file
def test_default_is_no_pointer_and_the_env_variable_names_one(tmp_path):
    assert rollback.pointer_path({}) is None
    assert rollback.pointer_path({rollback.POINTER_ENV: str(tmp_path / "p.json")}) == tmp_path / "p.json"
    assert rollback.DEFAULT_POINTER.as_posix() == "models/active.json"


def test_pointer_round_trip_and_validation(tmp_path):
    path = tmp_path / "p.json"
    rollback.write_pointer_atomic(path, Pointer(active="models/champion", previous="models/old", reason="x"))
    pointer = rollback.read_pointer(path)
    assert (pointer.active, pointer.previous, pointer.canary_enabled, pointer.reason) == ("models/champion", "models/old", True, "x")
    for bad in ("not json", "[]", "{}", '{"active": ""}', '{"active": "a", "previous": 3}'):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(RollbackError):
            rollback.read_pointer(path)
    with pytest.raises(RollbackError):
        rollback.read_pointer(tmp_path / "missing.json")


# ------------------------------------------------------------------------------------------------------- swap
def test_rollback_swaps_active_and_previous_and_writes_an_audit_line(dirs):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=b, previous=a)
    entry = rollback.rollback_to_previous(pointer_file, audit, reason="bad canary")
    pointer = rollback.read_pointer(pointer_file)
    assert (pointer.active, pointer.previous) == (str(a), str(b))
    assert pointer.canary_enabled is False                                       # a rollback also stops the canary
    assert entry["target_version"] == "ver-a"
    (line,) = audit_lines(audit)
    assert line["action"] == "rollback" and line["outcome"] == "swapped" and line["reason"] == "bad canary"
    assert line["from"] == str(b) and line["to"] == str(a) and line["actor"] == "cli" and line["ts"].endswith("Z")
    rollback.rollback_to_previous(pointer_file, audit)                         # and back again
    assert rollback.read_pointer(pointer_file).active == str(b)
    assert [x["outcome"] for x in audit_lines(audit)] == ["swapped", "swapped"]


def test_a_broken_target_is_refused_and_nothing_changes(dirs):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=b, previous=a)
    before = pointer_file.read_bytes()
    (a / "model.joblib").write_bytes(b"corrupted")                              # the manifest hash no longer matches
    with pytest.raises(RollbackError, match="does not load"):
        rollback.rollback_to_previous(pointer_file, audit)
    assert pointer_file.read_bytes() == before
    (line,) = audit_lines(audit)
    assert line["outcome"] == "refused" and line["to"] == str(a) and "does not load" in line["error"]


def test_missing_target_and_missing_previous_are_refused(dirs):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=b, previous=tmp_missing(a))
    with pytest.raises(RollbackError):
        rollback.rollback_to_previous(pointer_file, audit)
    seed_pointer(pointer_file, active=b, previous=None)
    with pytest.raises(RollbackError, match="no previous"):
        rollback.rollback_to_previous(pointer_file, audit)
    pointer_file.unlink()
    with pytest.raises(RollbackError, match="no previous"):
        rollback.rollback_to_previous(pointer_file, audit)
    assert [x["outcome"] for x in audit_lines(audit)] == ["refused"] * 3


def tmp_missing(path):
    return path.parent / "does_not_exist"


def test_promote_creates_the_pointer_with_the_default_directory_as_previous(dirs):
    a, b, pointer_file, audit = dirs
    entry = rollback.swap(pointer_file, str(b), audit_log=audit, reason="release", actor="cli", default_model_dir=a)
    pointer = rollback.read_pointer(pointer_file)
    assert (pointer.active, pointer.previous, pointer.canary_enabled) == (str(b), str(a), True)
    assert entry["action"] == "promote" and entry["from"] == str(a)
    with pytest.raises(RollbackError, match="already the active"):
        rollback.swap(pointer_file, str(b), audit_log=audit, reason="again", actor="cli")


# ------------------------------------------------------------------------------------- atomicity (simulated crashes)
def test_crash_before_the_rename_leaves_the_old_pointer_whole_and_no_temp_file(dirs, monkeypatch):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=b, previous=a)
    before = pointer_file.read_bytes()

    def crash(*args, **kwargs):
        raise OSError("simulated crash between the temp write and the rename")

    monkeypatch.setattr(rollback.os, "replace", crash)
    with pytest.raises(OSError, match="simulated crash"):
        rollback.rollback_to_previous(pointer_file, audit)
    assert pointer_file.read_bytes() == before                                   # the OLD pointer, byte for byte
    assert rollback.read_pointer(pointer_file).active == str(b)
    assert [p.name for p in pointer_file.parent.iterdir() if p.name.endswith(".tmp")] == []
    (line,) = audit_lines(audit)
    assert line["outcome"] == "failed" and "simulated crash" in line["error"]


def test_crash_while_writing_the_temp_file_leaves_the_old_pointer_whole(dirs, monkeypatch):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=b, previous=a)
    before = pointer_file.read_bytes()
    monkeypatch.setattr(rollback.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        rollback.rollback_to_previous(pointer_file, audit)
    assert pointer_file.read_bytes() == before
    assert [p for p in pointer_file.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_the_pointer_is_replaced_by_os_replace_of_a_complete_temp_file(dirs, monkeypatch):
    """The only operation that touches the pointer is ``os.replace`` of a file that is already complete and valid."""
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=b, previous=a)
    seen = []
    real_replace = os.replace

    def spy(source, target):
        seen.append((source, target, json.loads(open(source, encoding="utf-8").read())))
        return real_replace(source, target)

    monkeypatch.setattr(rollback.os, "replace", spy)
    rollback.rollback_to_previous(pointer_file, audit)
    ((source, target, content),) = seen
    assert target == pointer_file and os.path.dirname(source) == str(pointer_file.parent)    # same directory = same volume
    assert content["active"] == str(a) and content["previous"] == str(b)                      # complete before it is renamed


# ---------------------------------------------------------------------------------------------------------- CLI
def test_cli_rollback_to_previous(dirs, capsys):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=b, previous=a)
    code = rollback_cli.main(["--to", "previous", "--pointer", str(pointer_file), "--audit-log", str(audit),
                              "--reason", "drill"])
    assert code == 0 and json.loads(capsys.readouterr().out)["to"] == str(a)
    assert rollback.read_pointer(pointer_file).active == str(a)
    assert audit_lines(audit)[0]["reason"] == "drill"


def test_cli_refuses_with_exit_2_and_audits(dirs, capsys):
    a, b, pointer_file, audit = dirs
    code = rollback_cli.main(["--to", "previous", "--pointer", str(pointer_file), "--audit-log", str(audit)])
    assert code == 2 and "refused" in capsys.readouterr().err
    assert not pointer_file.exists()                                             # the CLI never creates a pointer on refusal
    assert audit_lines(audit)[0]["outcome"] == "refused"


def test_cli_promote_a_directory(dirs, capsys):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=a, previous=None)
    assert rollback_cli.main(["--to", str(b), "--pointer", str(pointer_file), "--audit-log", str(audit)]) == 0
    assert rollback.read_pointer(pointer_file).previous == str(a)


# -------------------------------------------------------------------------------------------- pipeline picks it up
def make_pipeline(dirs, tmp_path, profile="v4"):
    a, b, pointer_file, audit = dirs
    store = Store(f"sqlite:///{(tmp_path / 'p.db').as_posix()}")
    pipeline = ServingPipeline(load_config(profile=profile), store, a, active_pointer=pointer_file)
    pipeline.load()
    return pipeline


def test_pipeline_follows_the_pointer_after_a_swap_and_back(dirs, tmp_path):
    a, b, pointer_file, audit = dirs
    pipeline = make_pipeline(dirs, tmp_path)
    assert pipeline.reload_if_pointer_changed() is False                         # no pointer file: nothing happens
    assert pipeline.loaded.manifest.version == "ver-a"
    rollback.swap(pointer_file, str(b), audit_log=audit, reason="release", actor="cli", default_model_dir=a)
    assert pipeline.reload_if_pointer_changed() is True
    assert pipeline.loaded.manifest.version == "ver-b" and pipeline.model_dir == b
    assert pipeline.predict(dict(REQUEST), "reload-request-0001")["model_version"] == "ver-b"
    rollback.rollback_to_previous(pointer_file, audit)
    assert pipeline.reload_if_pointer_changed() is True
    assert pipeline.loaded.manifest.version == "ver-a"
    assert pipeline.predict(dict(REQUEST), "reload-request-0002")["model_version"] == "ver-a"
    assert pipeline.reload_if_pointer_changed() is False                         # already there: no reload


def test_pipeline_keeps_the_running_model_when_the_pointer_names_a_bad_directory(dirs, tmp_path):
    a, b, pointer_file, audit = dirs
    pipeline = make_pipeline(dirs, tmp_path)
    (b / "model.joblib").write_bytes(b"corrupted")
    seed_pointer(pointer_file, active=b, previous=a)                              # hand-written pointer, bypassing the CLI check
    assert pipeline.reload_if_pointer_changed() is False
    assert pipeline.loaded.manifest.version == "ver-a" and pipeline.status == "ready"
    assert pipeline.reload_if_pointer_changed() is False                          # the rejected target is not retried
    pointer_file.write_text("{ not json", encoding="utf-8")
    assert pipeline.reload_if_pointer_changed() is False and pipeline.loaded.manifest.version == "ver-a"


def test_a_swap_does_not_leak_state_between_versions(dirs, tmp_path):
    """Scores are stored under the version that made the prediction, so rolling back starts with the old version's own state."""
    a, b, pointer_file, audit = dirs
    pipeline = make_pipeline(dirs, tmp_path)
    request = dict(REQUEST)
    pipeline.predict(request, "leak-request-0001")
    pipeline.clock = lambda: datetime.now(UTC) + timedelta(minutes=40)           # feedback arrives 40 minutes later
    pipeline.feedback("leak-request-0001", 30.0)
    assert len(pipeline.store.v4_scores("ver-a", None, 10)) == 1
    rollback.swap(pointer_file, str(b), audit_log=audit, reason="release", actor="cli", default_model_dir=a)
    pipeline.reload_if_pointer_changed()
    assert pipeline.store.v4_scores("ver-b", None, 10) == []                      # the new version starts empty
    pipeline.predict(request, "leak-request-0002")
    pipeline.feedback("leak-request-0002", 30.0)
    assert len(pipeline.store.v4_scores("ver-b", None, 10)) == 1 and len(pipeline.store.v4_scores("ver-a", None, 10)) == 1
    # an outcome for a prediction of the OLD version arriving after the swap does not touch the new version's state
    pipeline.store.log_prediction({**pipeline.store.get_prediction("leak-request-0001"), "request_id": "leak-request-0003",
                                   "inputs": json.loads(pipeline.store.get_prediction("leak-request-0001")["inputs"])})
    pipeline.feedback("leak-request-0003", 30.0)
    assert len(pipeline.store.v4_scores("ver-b", None, 10)) == 1 and len(pipeline.store.v4_scores("ver-a", None, 10)) == 1


# ------------------------------------------------------------------------------------ automatic canary disable
def alert(arm="challenger", level="version", code="coverage_low", version="ver-b"):
    return {"code": code, "slice": {"model_version": version, "arm": arm, "path": "primary", "level": level, "key": None},
            "n": 200, "value": 0.61, "threshold": 0.70, "message": "x"}


class Counter:
    def __init__(self, report):
        self.report, self.calls = report, 0

    def __call__(self):
        self.calls += 1
        return self.report


ENABLED = {rollback.AUTO_ROLLBACK_ENV: "1"}


def test_the_old_name_is_an_alias_of_the_canary_disable():
    assert rollback.auto_rollback_if_canary_bad is rollback.auto_disable_canary_if_bad


def test_auto_is_a_no_op_unless_the_env_variable_is_1(dirs):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=a, previous=b)
    before = pointer_file.read_bytes()
    monitor = Counter({"alerts": [alert()]})
    for env in ({}, {rollback.AUTO_ROLLBACK_ENV: "0"}, {rollback.AUTO_ROLLBACK_ENV: "true"}):
        result = rollback.auto_disable_canary_if_bad(monitor, pointer_file=pointer_file, audit_log=audit, env=env)
        assert result == {"acted": False, "reason": "disabled"}
    assert monitor.calls == 0 and pointer_file.read_bytes() == before and not audit.exists()


def test_auto_only_disables_the_canary_and_never_swaps_the_model(dirs):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=a, previous=b)
    result = rollback.auto_disable_canary_if_bad(Counter({"alerts": [alert()]}), pointer_file=pointer_file,
                                                 audit_log=audit, env=ENABLED)
    assert result["acted"] is True and "canary coverage 0.610" in result["reason"]
    pointer = rollback.read_pointer(pointer_file)
    assert (pointer.active, pointer.previous, pointer.canary_enabled) == (str(a), str(b), False)   # champion stays, canary off
    (line,) = audit_lines(audit)
    assert line["action"] == "canary_disabled" and line["actor"] == "auto" and line["outcome"] == "disabled"
    assert line["active"] == str(a) and "canary coverage" in line["reason"]


def test_auto_works_without_a_previous_model_and_does_not_need_the_target_to_load(dirs):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=tmp_missing(a), previous=None)              # active dir need not even exist: nothing loads
    result = rollback.auto_disable_canary_if_bad({"alerts": [alert()]}, pointer_file=pointer_file, audit_log=audit, env=ENABLED)
    assert result["acted"] is True
    assert rollback.read_pointer(pointer_file).active == str(tmp_missing(a))


def test_auto_runs_once_the_second_call_finds_the_canary_already_off(dirs):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=a, previous=b)
    report = {"alerts": [alert()]}
    assert rollback.auto_disable_canary_if_bad(report, pointer_file=pointer_file, audit_log=audit, env=ENABLED)["acted"]
    again = rollback.auto_disable_canary_if_bad(report, pointer_file=pointer_file, audit_log=audit, env=ENABLED)
    assert again == {"acted": False, "reason": "canary already disabled"} and len(audit_lines(audit)) == 1


@pytest.mark.parametrize("alerts", [
    [],
    [alert(arm="champion")],                                                      # the champion arm's alert is not a canary alert
    [alert(code="bias_high")],
    [alert(code="group_coverage_low", level="group")],
    [alert(level="group")],
])
def test_auto_does_nothing_without_a_challenger_coverage_alert(dirs, alerts):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=a, previous=b)
    before = pointer_file.read_bytes()
    result = rollback.auto_disable_canary_if_bad({"alerts": alerts}, pointer_file=pointer_file, audit_log=audit, env=ENABLED)
    assert result == {"acted": False, "reason": "no canary coverage alert"}
    assert pointer_file.read_bytes() == before and not audit.exists()


def test_auto_creates_a_pointer_for_the_served_directory_when_there_is_none(dirs):
    a, b, pointer_file, audit = dirs
    result = rollback.auto_disable_canary_if_bad({"alerts": [alert()]}, pointer_file=pointer_file, audit_log=audit,
                                                 env=ENABLED, default_active=a)
    pointer = rollback.read_pointer(pointer_file)
    assert result["acted"] and (pointer.active, pointer.previous, pointer.canary_enabled) == (str(a), None, False)


def test_auto_without_any_pointer_only_audits(dirs):
    a, b, pointer_file, audit = dirs
    result = rollback.auto_disable_canary_if_bad({"alerts": [alert()]}, pointer_file=None, audit_log=audit, env=ENABLED)
    assert result["acted"] and not pointer_file.exists()
    assert audit_lines(audit)[0]["pointer"] is None and audit_lines(audit)[0]["action"] == "canary_disabled"


def test_a_crash_while_disabling_the_canary_leaves_the_pointer_whole(dirs, monkeypatch):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=a, previous=b)
    before = pointer_file.read_bytes()
    monkeypatch.setattr(rollback.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError, match="crash"):
        rollback.auto_disable_canary_if_bad({"alerts": [alert()]}, pointer_file=pointer_file, audit_log=audit, env=ENABLED)
    assert pointer_file.read_bytes() == before and rollback.read_pointer(pointer_file).canary_enabled is True


def test_the_pipeline_stops_the_canary_when_the_pointer_says_so(v4_cfg, dirs, tmp_path):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=a, previous=None)
    store = Store(f"sqlite:///{(tmp_path / 'c.db').as_posix()}")
    pipeline = ServingPipeline(v4_cfg, store, a, challenger_dir=b, canary_percent=100, active_pointer=pointer_file)
    pipeline.load()
    assert pipeline.predict(dict(REQUEST), "canary-flag-0001")["model_version"] == "ver-b"
    rollback.auto_disable_canary_if_bad({"alerts": [alert()]}, pointer_file=pointer_file, audit_log=audit, env=ENABLED)
    assert pipeline.reload_if_pointer_changed() is False                           # same model: nothing reloaded
    assert pipeline.canary_enabled is False
    assert pipeline.predict(dict(REQUEST), "canary-flag-0002")["model_version"] == "ver-a"   # the champion keeps serving
    assert pipeline.loaded.manifest.version == "ver-a"


@pytest.fixture(scope="module")
def v4_cfg():
    return load_config(profile="v4")


# ------------------------------------------------------------------------ OPD_MODEL_DIR and OPD_ROLLBACK_LOG (V4 pod)
def test_served_model_dir_prefers_opd_model_dir_over_the_configured_one():
    assert rollback.served_model_dir("models/champion", {}) == "models/champion"
    assert rollback.served_model_dir("models/champion", {rollback.MODEL_DIR_ENV: ""}) == "models/champion"
    assert rollback.served_model_dir("models/champion", {rollback.MODEL_DIR_ENV: "/app/models/champion_v4"}) \
        == "/app/models/champion_v4"


def test_audit_log_path_default_and_env(tmp_path):
    default = rollback.audit_log_path({}, tmp_path)
    assert default == tmp_path / "results" / "ops" / "rollback_log.jsonl"
    assert rollback.audit_log_path({rollback.AUDIT_LOG_ENV: str(tmp_path / "x.jsonl")}, tmp_path) == tmp_path / "x.jsonl"


def test_cli_first_promotion_records_opd_model_dir_as_previous_and_previous_returns_to_it(dirs, monkeypatch, capsys):
    """No pointer file and OPD_MODEL_DIR set: the active model is OPD_MODEL_DIR (not the config model_dir), so the first
    promotion records it as 'previous' and ``--to previous`` can return to it. The audit log goes to OPD_ROLLBACK_LOG."""
    a, b, pointer_file, audit = dirs
    monkeypatch.setenv(rollback.MODEL_DIR_ENV, str(a))
    monkeypatch.setenv(rollback.AUDIT_LOG_ENV, str(audit))
    monkeypatch.setenv(rollback.POINTER_ENV, str(pointer_file))
    assert rollback_cli.main(["--to", str(b)]) == 0
    entry = json.loads(capsys.readouterr().out)
    assert entry["from"] == str(a) and entry["to"] == str(b)
    pointer = rollback.read_pointer(pointer_file)
    assert pointer.active == str(b) and pointer.previous == str(a)
    assert rollback_cli.main(["--to", "previous"]) == 0
    assert rollback.read_pointer(pointer_file).active == str(a)
    assert [line["outcome"] for line in audit_lines(audit)] == ["swapped", "swapped"]


def test_cli_without_opd_model_dir_still_uses_the_configured_directory(dirs, monkeypatch, capsys):
    a, b, pointer_file, audit = dirs
    monkeypatch.delenv(rollback.MODEL_DIR_ENV, raising=False)
    monkeypatch.delenv(rollback.AUDIT_LOG_ENV, raising=False)
    assert rollback_cli.main(["--to", str(b), "--pointer", str(pointer_file), "--audit-log", str(audit)]) == 0
    configured = load_config()["serving"]["model_dir"]
    assert rollback.read_pointer(pointer_file).previous == configured
    capsys.readouterr()


def test_promoting_the_directory_named_by_opd_model_dir_is_refused_as_already_active(dirs, monkeypatch, capsys):
    a, b, pointer_file, audit = dirs
    monkeypatch.setenv(rollback.MODEL_DIR_ENV, str(a))
    assert rollback_cli.main(["--to", str(a), "--pointer", str(pointer_file), "--audit-log", str(audit)]) == 2
    assert "already the active model" in capsys.readouterr().err
    assert not pointer_file.exists()


def test_auto_disable_writes_its_audit_line_to_opd_rollback_log(dirs):
    a, b, pointer_file, audit = dirs
    seed_pointer(pointer_file, active=a, previous=None)
    report = {"alerts": [{"code": rollback.COVERAGE_LOW, "slice": {"arm": "challenger", "level": "version"},
                          "value": 0.5, "threshold": 0.7, "n": 100}]}
    result = rollback.auto_disable_canary_if_bad(report, pointer_file=pointer_file, env={
        rollback.AUTO_ROLLBACK_ENV: "1", rollback.AUDIT_LOG_ENV: str(audit)})
    assert result["acted"] is True
    assert audit_lines(audit)[0]["action"] == "canary_disabled"
