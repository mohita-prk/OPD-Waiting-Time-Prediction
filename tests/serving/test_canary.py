"""Canary and shadow serving of a challenger (V4 profile) and the V3 invariance (plan S6)."""

import hashlib
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ops_helpers import REQUEST, copy_model_dir

from opd.config import load_config
from opd.serving.pipeline import ServingPipeline, canary_assignment
from opd.serving.store import Store

GOLDEN = Path(__file__).with_name("golden_v3_predict.json")


@pytest.fixture(scope="module")
def v4_cfg():
    return load_config(profile="v4")


@pytest.fixture()
def models(deployed_model, tmp_path):
    champion = copy_model_dir(deployed_model / "champion", tmp_path / "champion", "champ-1")
    challenger = copy_model_dir(deployed_model / "challenger", tmp_path / "challenger", "chall-2")
    return champion, challenger


def build(cfg, tmp_path, champion, name="a", **kwargs):
    store = Store(f"sqlite:///{(tmp_path / f'{name}.db').as_posix()}")
    pipeline = ServingPipeline(cfg, store, champion, **kwargs)
    pipeline.load()
    return pipeline


def logged(pipeline, request_id):
    row = pipeline.store.get_prediction(request_id)
    row["inputs"] = json.loads(row["inputs"])
    row.pop("created_at")
    return row


def ids(n, prefix="canary"):
    return [f"{prefix}-{i:06d}" for i in range(n)]


# -------------------------------------------------------------------------------------------------- assignment
def test_assignment_is_the_documented_hash_rule():
    for request_id in ids(50):
        expected = int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16) % 100 < 30
        assert canary_assignment(request_id, 30) is expected


def test_assignment_is_deterministic_and_close_to_the_percentage():
    first = [canary_assignment(i, 10) for i in ids(20000)]
    assert first == [canary_assignment(i, 10) for i in ids(20000)]
    assert 0.09 <= sum(first) / len(first) <= 0.11
    assert 0.48 <= sum(canary_assignment(i, 50) for i in ids(20000)) / 20000 <= 0.52


def test_assignment_zero_never_and_100_always():
    assert not any(canary_assignment(i, 0) for i in ids(2000))
    assert all(canary_assignment(i, 100) for i in ids(2000))


def test_assignment_percentages_are_nested():
    """A request in the 5% canary is also in the 20% canary, so raising the percentage only adds requests."""
    assert all(canary_assignment(i, 20) for i in ids(5000) if canary_assignment(i, 5))


# -------------------------------------------------------------------------------------- 0 percent = no canary at all
def test_zero_percent_is_identical_to_a_pipeline_without_a_challenger(v4_cfg, models, tmp_path):
    champion, challenger = models
    plain = build(v4_cfg, tmp_path, champion, "plain")
    zero = build(v4_cfg, tmp_path, champion, "zero", challenger_dir=challenger, canary_percent=0)
    config_default = build(v4_cfg, tmp_path, champion, "cfg", challenger_dir=challenger)       # config canary_percent: 0
    assert zero.challenger is None and config_default.challenger is None and v4_cfg["serving"]["canary_percent"] == 0
    for request_id in ids(15):
        expected = plain.predict(dict(REQUEST), request_id)
        assert zero.predict(dict(REQUEST), request_id) == expected
        assert config_default.predict(dict(REQUEST), request_id) == expected
        assert logged(zero, request_id) == logged(plain, request_id) == logged(config_default, request_id)
        assert "arm" not in logged(zero, request_id)["inputs"]["v4_output"]


def test_a_directory_with_no_percentage_in_canary_mode_is_inert(v4_cfg, models, tmp_path):
    champion, challenger = models
    pipeline = build(v4_cfg, tmp_path, champion, challenger_dir=challenger, challenger_mode="canary")
    assert pipeline.challenger is None and pipeline._arm("anything-0001") is None


def test_v3_profile_ignores_a_challenger_entirely(models, tmp_path):
    champion, challenger = models
    pipeline = build(load_config(profile="v3"), tmp_path, champion, challenger_dir=challenger, canary_percent=100)
    assert pipeline.challenger is None
    assert pipeline.predict(dict(REQUEST), "v3-request-0001")["model_version"] == "champ-1"


# ------------------------------------------------------------------------------------------------ canary serving
def test_canary_serves_the_assigned_fraction_from_the_challenger_and_logs_version_and_arm(v4_cfg, models, tmp_path):
    champion, challenger = models
    pipeline = build(v4_cfg, tmp_path, champion, challenger_dir=challenger, canary_percent=50)
    assert pipeline.challenger is not None
    served = {}
    for request_id in ids(40):
        result = pipeline.predict(dict(REQUEST), request_id)
        arm = "challenger" if canary_assignment(request_id, 50) else "champion"
        served[request_id] = arm
        assert result["model_version"] == ("chall-2" if arm == "challenger" else "champ-1")
        row = logged(pipeline, request_id)
        assert row["model_version"] == result["model_version"]
        assert row["inputs"]["v4_output"]["arm"] == arm and row["inputs"]["v4_output"]["model_version"] == row["model_version"]
    assert 5 < sum(a == "challenger" for a in served.values()) < 35                 # both arms really were used


def test_the_arm_does_not_change_the_response_shape(v4_cfg, models, tmp_path):
    champion, challenger = models
    plain = build(v4_cfg, tmp_path, champion, "plain")
    canary = build(v4_cfg, tmp_path, champion, "canary", challenger_dir=challenger, canary_percent=100)
    assert set(canary.predict(dict(REQUEST), "shape-request-0001")) == set(plain.predict(dict(REQUEST), "shape-request-0001"))


def test_challenger_state_is_keyed_by_its_own_version_and_never_leaks(v4_cfg, models, tmp_path):
    champion, challenger = models
    pipeline = build(v4_cfg, tmp_path, champion, challenger_dir=challenger, canary_percent=50)
    pipeline.clock = lambda: datetime.now(UTC) + timedelta(minutes=40)
    by_arm = {"champion": [], "challenger": []}
    for request_id in ids(40):
        pipeline.predict(dict(REQUEST), request_id)
        by_arm["challenger" if canary_assignment(request_id, 50) else "champion"].append(request_id)
    for request_ids in by_arm.values():
        for request_id in request_ids[:3]:
            pipeline.feedback(request_id, 30.0)
    store = pipeline.store
    assert len(store.v4_scores("champ-1", None, 100)) == 3 and len(store.v4_scores("chall-2", None, 100)) == 3
    assert store.v4_groups("champ-1") == store.v4_groups("chall-2") == ["General|New Wing"]
    # the ACI state of each version moved on its own key only
    assert store.v4_alpha_state("champ-1", ["General|New Wing"], 0.2) != {} and store.v4_alpha_state(
        "chall-2", ["General|New Wing"], 0.2) != {}


def test_canary_off_in_the_pointer_serves_the_champion_only(v4_cfg, models, tmp_path):
    champion, challenger = models
    pipeline = build(v4_cfg, tmp_path, champion, challenger_dir=challenger, canary_percent=100)
    assert pipeline.predict(dict(REQUEST), "off-request-0001")["model_version"] == "chall-2"
    pipeline.canary_enabled = False
    result = pipeline.predict(dict(REQUEST), "off-request-0002")
    assert result["model_version"] == "champ-1" and "arm" not in logged(pipeline, "off-request-0002")["inputs"]["v4_output"]


def test_a_challenger_with_the_champions_version_is_not_used(v4_cfg, deployed_model, tmp_path):
    same = copy_model_dir(deployed_model / "challenger", tmp_path / "same", "test-1")
    pipeline = build(v4_cfg, tmp_path, deployed_model / "champion", challenger_dir=same, canary_percent=100)
    assert pipeline.challenger is None                                              # shared version = shared state


def test_a_challenger_that_does_not_load_is_not_used(v4_cfg, models, tmp_path):
    champion, challenger = models
    (challenger / "model.joblib").write_bytes(b"corrupted")
    pipeline = build(v4_cfg, tmp_path, champion, challenger_dir=challenger, canary_percent=100)
    assert pipeline.challenger is None
    assert pipeline.predict(dict(REQUEST), "broken-request-0001")["model_version"] == "champ-1"


# --------------------------------------------------------------------------------------------------- shadow mode
def test_shadow_mode_serves_the_champion_and_logs_the_challenger(v4_cfg, models, tmp_path):
    champion, challenger = models
    plain = build(v4_cfg, tmp_path, champion, "plain")
    shadow = build(v4_cfg, tmp_path, champion, "shadow", challenger_dir=challenger, challenger_mode="shadow")
    assert shadow.challenger is not None
    for request_id in ids(12):
        result = shadow.predict(dict(REQUEST), request_id)
        assert result == plain.predict(dict(REQUEST), request_id)                    # exactly what the champion alone says
        assert result["model_version"] == "champ-1"
        row = logged(shadow, request_id)
        assert row["model_version"] == "champ-1" and row["inputs"]["v4_output"]["arm"] == "champion"
    joined = shadow.store.shadow_joined_v4()
    assert len(joined) == 12 and set(joined["challenger_version"]) == {"chall-2"} and set(joined["champion_version"]) == {"champ-1"}
    assert (joined["challenger_p90"] >= joined["challenger_p10"]).all()


def test_shadow_work_is_deferred_when_the_caller_asks_for_it(v4_cfg, models, tmp_path):
    champion, challenger = models
    shadow = build(v4_cfg, tmp_path, champion, challenger_dir=challenger, challenger_mode="shadow")
    deferred: list = []
    shadow.predict(dict(REQUEST), "defer-request-0001", defer=deferred)
    assert len(shadow.store.shadow_joined_v4()) == 0 and len(deferred) == 2          # old shadow model + challenger
    for task in deferred:
        task()
    assert len(shadow.store.shadow_joined_v4()) == 1


def test_a_failing_challenger_never_disturbs_the_champion(v4_cfg, models, tmp_path, monkeypatch):
    champion, challenger = models
    shadow = build(v4_cfg, tmp_path, champion, challenger_dir=challenger, challenger_mode="shadow")

    def boom(*args, **kwargs):
        raise RuntimeError("challenger exploded")

    monkeypatch.setattr(shadow.challenger, "_compute", boom)
    assert shadow.predict(dict(REQUEST), "boom-request-0001")["model_version"] == "champ-1"
    assert len(shadow.store.shadow_joined_v4()) == 0


def _same_up_to_float_noise(actual, expected, rel_tol=1e-9):
    """Exact equality for everything except floats, which may differ by a few ULP across platforms."""
    if isinstance(expected, float) and isinstance(actual, float):
        return math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=1e-12)
    if isinstance(expected, dict) and isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(_same_up_to_float_noise(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and all(_same_up_to_float_noise(a, e) for a, e in zip(actual, expected, strict=True))
    return actual == expected


# ------------------------------------------------------------------------------------------------- V3 invariance
def test_v3_predict_and_log_record_are_identical_to_the_recorded_baseline(deployed_model, tmp_path):
    """tests/serving/golden_v3_predict.json was written from the V3 pipeline BEFORE the canary code existed. The response
    and the stored record must match it exactly (the test model is rebuilt with the fixed seeds of tests/helpers.py)."""
    from helpers import build_model_dir

    build_model_dir(tmp_path / "champion", "hybrid")
    store = Store(f"sqlite:///{(tmp_path / 'v3.db').as_posix()}")
    pipeline = ServingPipeline(load_config(profile="v3"), store, tmp_path / "champion", None)
    pipeline.load()
    request = {**REQUEST, "visit_date": "2026-03-02"}
    result = pipeline.predict(request, "golden-request-0001")
    record = store.get_prediction("golden-request-0001")
    record.pop("created_at")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert json.dumps(result, sort_keys=True) == json.dumps(golden["response"], sort_keys=True)
    # The golden file was written on Windows; the stored floats can differ in the last bit on another CPU/BLAS (Linux CI).
    assert _same_up_to_float_noise(record, golden["record"])
