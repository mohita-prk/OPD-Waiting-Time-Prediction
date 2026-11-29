"""Amendment V4-3 hierarchy in the V4 serving pipeline (behind ``hierarchy.enabled``): location offsets per wing / wing|dept /
unit with backoff, a blended margin per support stratum with ACI on the finest group, bounded influence of one outcome,
atomic per-level folds. With the flag OFF everything is byte-identical to a pipeline without the block.

Small synthetic models only (the session fixture ``deployed_model``); every constant here is written by the test into its
own temporary json (``r`` 0.05, ``sigma`` 0.1) and nothing reads results/.
"""

import json
import shutil
from datetime import timedelta

import numpy as np
import pytest
from sqlalchemy import func, select

from opd.calibration.hierarchy import level_keys
from opd.calibration.mondrian import POOLED_GROUP
from opd.calibration.shrinkage import apply_offset_minutes
from opd.config import load_config
from opd.serving import store as store_module
from opd.serving.pipeline import ServingPipeline
from opd.serving.store import Store, aci_key, conformal_scores_v4, online_state, parse_iso

REQUEST = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.0, "department": "General",
           "wing": "New Wing", "visit_date": None}
VERSION = "test-1"
R, SIGMA, KAPPA_S, CLIP_C = 0.05, 0.1, 25.0, 3.0
WING, WD, UNIT = "wing:New Wing", "wd:New Wing|General", "unit:default|New Wing|General"
FINEST = "in|General|New Wing"


@pytest.fixture()
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 'hier.db').as_posix()}")


def write_r(tmp_path, **frozen):
    path = tmp_path / "hierarchy_r.json"
    path.write_text(json.dumps({"r": R, "sigma": SIGMA, **frozen}), encoding="utf-8")
    return path


def make(store, model_dir, tmp_path, *, block="on", r_file=None):
    """``block``: 'on' (enabled, temporary r file), 'absent' (no hierarchy key at all), 'off' (enabled false)."""
    cfg = load_config(profile="v4")
    cfg["serving"]["cache_ttl_seconds"] = 0
    cfg["serving"].pop("shrinkage_r_file", None)
    pipe = ServingPipeline(cfg, store, model_dir)
    if block == "absent":
        pipe.v4_cfg.pop("hierarchy", None)
    elif block == "off":
        pipe.v4_cfg["hierarchy"] = {**pipe.v4_cfg["hierarchy"], "enabled": False}
    else:
        pipe.v4_cfg["hierarchy"] = {"enabled": True, "kappa_s": KAPPA_S, "clip_c": CLIP_C,
                                    "r_file": str(r_file or write_r(tmp_path))}
    pipe.load()
    return pipe


@pytest.fixture()
def on(store, deployed_model, tmp_path):
    return make(store, deployed_model / "champion", tmp_path)


def feedback_at(pipe, request_id, actual, minutes=600):
    pipe.clock = lambda: parse_iso(pipe.store.get_prediction(request_id)["created_at"]) + timedelta(minutes=minutes)
    return pipe.feedback(request_id, actual)


def logged(store, request_id):
    return json.loads(store.get_prediction(request_id)["inputs"])["v4_output"]["offset"]


def state_rows(store):
    with store.engine.connect() as conn:
        return {k: (float(v), int(n)) for k, v, n in conn.execute(select(online_state.c.key, online_state.c.value, online_state.c.n)).all()}


def state_of(store, key, version=VERSION):
    return store.v4_offset_state(version, [key]).get(key)


def count(store, table):
    with store.engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(table)).scalar())


# ----------------------------------------------------------------------------------------------- (a) flag off
def test_flag_off_responses_rows_and_state_are_identical_to_a_pipeline_without_the_block(deployed_model, tmp_path):
    outputs = []
    for name, block in (("absent", "absent"), ("off", "off")):
        db = Store(f"sqlite:///{(tmp_path / (name + '.db')).as_posix()}")
        pipe = make(db, deployed_model / "champion", tmp_path, block=block)
        assert pipe.hier["enabled"] is False
        responses = []
        for i in range(3):
            responses.append(pipe.predict(REQUEST, f"req-hier-a-{i:04d}"))
            feedback_at(pipe, f"req-hier-a-{i:04d}", 12.0 + 20 * i)
        responses.append(pipe.predict({**REQUEST, "patients_ahead": 500}, "req-hier-a-9999"))
        rows = []
        for i in [0, 1, 2, 9999]:
            row = db.get_prediction(f"req-hier-a-{i:04d}")
            row.pop("created_at")
            rows.append(row)
        scores = sorted(db.v4_score_rows(VERSION, 100))
        outputs.append((responses, rows, scores, {k: v for k, v in state_rows(db).items() if not k.startswith("bias:v4")}))
    assert outputs[0] == outputs[1]
    assert all("hier" not in json.loads(row["inputs"])["v4_output"]["offset"] for row in outputs[0][1])


# ----------------------------------------------------------------------------------------------- (b) unseen = parent
def test_unseen_everything_has_offset_exactly_zero_and_the_pooled_margin(on, store):
    on.predict({**REQUEST, "site": "Brand New", "wing": "Annexe", "department": "Paediatrics"}, "req-hier-b-0001")
    off = logged(store, "req-hier-b-0001")
    assert off["log_offset"] == 0.0 and off["hier"]["per_level_offsets"] == [0.0, 0.0, 0.0] and off["hier"]["per_level_n"] == [0, 0, 0]
    assert off["unit"] == "unit:Brand New|Annexe|Paediatrics" and off["n"] == 0 and off["enabled"] is True
    row = store.get_prediction("req-hier-b-0001")
    pooled = on._seeded_calibrator(False).pooled                       # seeds have no department: they feed the pooled level only
    lows, highs = pooled.interval(row["p10_raw"], row["p90_raw"])
    assert row["p10"] == pytest.approx(float(np.ravel(lows)[0])) and row["p90"] == pytest.approx(float(np.ravel(highs)[0]))


def test_an_unseen_department_takes_exactly_its_parents_margin_and_offset(on, store):
    on.predict(REQUEST, "req-hier-b-0002")
    feedback_at(on, "req-hier-b-0002", 70.0)                           # gives wing, wing|dept, unit and the scale levels one outcome
    paed = {**REQUEST, "department": "Paediatrics"}
    on.predict(paed, "req-hier-b-0003")
    row, off = store.get_prediction("req-hier-b-0003"), logged(store, "req-hier-b-0003")
    assert off["hier"]["scale_keys"][0] == "in|Paediatrics|New Wing" and off["hier"]["per_level_n"] == [1, 0, 0]
    assert off["hier"]["per_level_offsets"][1:] == [0.0, 0.0] and off["log_offset"] == off["hier"]["per_level_offsets"][0] != 0.0
    calibrator = on._seeded_calibrator(False)
    for key, score in store.v4_score_rows(VERSION, 10):
        assert key == FINEST
        calibrator.add_score_chain(["in|General|New Wing", "in|New Wing", "in", POOLED_GROUP], score)
    q_parent, _ = calibrator.margin_chain(["in|New Wing", "in", POOLED_GROUP], None, KAPPA_S)
    assert calibrator.margin_chain(["in|Paediatrics|New Wing", "in|New Wing", "in", POOLED_GROUP], None, KAPPA_S)[0] == q_parent
    shifted = [float(v) for v in apply_offset_minutes([row["p10_raw"], row["p50_raw"], row["p90_raw"]], off["log_offset"])]
    lows, highs = calibrator.pooled.interval_at_margin(shifted[0], shifted[2], q_parent)
    assert row["p10"] == pytest.approx(float(lows), abs=1e-6) and row["p90"] == pytest.approx(float(highs), abs=1e-6)


# ----------------------------------------------------------------------------------------------- (c) each level folded once
def test_feedback_folds_each_location_level_once_and_a_new_site_inherits_from_the_wing(on, store):
    on.predict(REQUEST, "req-hier-c-0001")
    feedback_at(on, "req-hier-c-0001", 90.0)                            # a long wait: a clearly positive residual
    row = store.get_prediction("req-hier-c-0001")
    assert [state_of(store, k)[1] for k in (WING, WD, UNIT)] == [1, 1, 1]
    expected = min(float(np.log1p(90.0) - np.log1p(row["p50_raw"])), CLIP_C * SIGMA)
    for key in (WING, WD, UNIT):
        assert state_of(store, key)[0] == pytest.approx(expected)       # w = 1 at n = 0 and the pull is clipped at c sigma
    # a different site, another department: only the wing level has data
    on.predict({**REQUEST, "site": "North", "department": "Paediatrics"}, "req-hier-c-0002")
    off = logged(store, "req-hier-c-0002")
    assert off["unit"] == "unit:North|New Wing|Paediatrics" and off["hier"]["per_level_n"] == [1, 0, 0]
    assert off["hier"]["per_level_offsets"][0] == pytest.approx(expected * (1 / (1 + 1 / R)))
    assert off["log_offset"] > 0.0 and off["hier"]["per_level_offsets"][1:] == [0.0, 0.0]
    # the same department at the new site: the wing|dept level holds the same rows as the wing (n 1 = 1), so with V4-4 C1 it adds 0
    on.predict({**REQUEST, "site": "North"}, "req-hier-c-0003")
    off = logged(store, "req-hier-c-0003")
    assert off["hier"]["per_level_n"] == [1, 1, 0] and off["hier"]["per_level_offsets"][1:] == [0.0, 0.0]
    assert off["log_offset"] == pytest.approx(expected * (1 / (1 + 1 / R)))


# ----------------------------------------------------------------------------------------------- (d) bounded influence
def test_five_zero_minute_outcomes_at_the_start_each_move_the_median_by_less_than_ten_percent(on, store):
    """The location part (the offset) is what is bounded here, so the assertion is on the MEDIAN. The headline estimate also
    contains the margin, which legitimately widens when a 0-minute outcome becomes a large conformal score and ACI lowers
    alpha_t (this tiny model has 75 seed scores); that is the calibrator at work, not the offset, and is not asserted."""
    medians = [on.predict(REQUEST, "req-hier-d-0000")["median"]]
    offsets = [0.0]
    for i in range(5):
        shown = on.predict(REQUEST, f"req-hier-d-{i + 1:04d}")
        feedback_at(on, shown["request_id"], 0.0)
        medians.append(on.predict(REQUEST, f"req-hier-d-after{i}")["median"])
        offsets.append(logged(store, f"req-hier-d-after{i}")["log_offset"])
    steps = [abs(b - a) / a for a, b in zip(medians, medians[1:], strict=False)]
    assert medians[0] > 20.0 and max(steps) < 0.10, steps
    # first outcome: n = 1 at every level, k = r / (1 + r) each, the pulled value is clipped at c * sigma
    assert offsets[1] < 0.0 and abs(offsets[1]) <= 3 * (R / (1 + R)) * CLIP_C * SIGMA + 1e-12
    # every later step moves the total offset by at most what the three levels can move: sum_l (k_l' m_l' - k_l m_l) < 3 * c * sigma * (n + 1) r / (1 + (n + 1) r)
    assert max(abs(b - a) for a, b in zip(offsets, offsets[1:], strict=False)) < 3 * CLIP_C * SIGMA * (6 * R) / (1 + 6 * R)


def test_the_margin_is_capped_so_repeated_zero_minute_outcomes_cannot_explode_the_range(on, store):
    """F8: the margin of every level is at most c * sigma (= 0.3 here), so the shown high end can never exceed
    (shifted_high + 1) * exp(c * sigma) - 1, where shifted_high is the offset-adjusted p90 before the margin."""
    cap = CLIP_C * SIGMA
    for i in range(4):
        on.predict(REQUEST, f"req-hier-cap-{i:04d}")
        feedback_at(on, f"req-hier-cap-{i:04d}", 0.0)
    on.predict(REQUEST, "req-hier-cap-final")
    row, off = store.get_prediction("req-hier-cap-final"), logged(store, "req-hier-cap-final")
    shifted = [float(v) for v in apply_offset_minutes([row["p10_raw"], row["p50_raw"], row["p90_raw"]], off["log_offset"])]
    ceiling = (shifted[2] + 1.0) * float(np.exp(cap)) - 1.0
    assert row["p90"] <= ceiling + 1e-6
    assert row["p10"] >= (shifted[0] + 1.0) * float(np.exp(-cap)) - 1.0 - 1e-6
    assert row["p90"] > shifted[2]                                       # the margin is still used (the cap is not a zero)


def test_headline_estimate_change_after_one_zero_minute_outcome_is_measured_not_forced(on, store, capsys):
    """Measurement (task 1e): flag on, empty database, ONE 0-minute outcome. The number is printed and only what is certain
    is asserted: the median (location) moves by less than 10% and the margin is capped, so the estimate cannot rise above
    its pre-feedback high end."""
    before = on.predict(REQUEST, "req-hier-m-0001")
    feedback_at(on, "req-hier-m-0001", 0.0)
    after = on.predict(REQUEST, "req-hier-m-0002")
    e0, e1 = store.get_prediction("req-hier-m-0001")["estimate"], store.get_prediction("req-hier-m-0002")["estimate"]
    relative = (e1 - e0) / e0
    median_rel = (after["median"] - before["median"]) / before["median"]
    with capsys.disabled():
        print(f"\nHEADLINE_ESTIMATE_CHANGE_AFTER_ONE_ZERO_MIN_FEEDBACK: estimate {e0:.4f} -> {e1:.4f} = {relative:+.4%};"
              f" median {before['median']} -> {after['median']} = {median_rel:+.4%}")
    assert abs(median_rel) < 0.10
    assert after["range"]["high"] <= before["range"]["high"] * float(np.exp(CLIP_C * SIGMA)) + 1.0


# ----------------------------------------------------------------------------------------------- (e) ACI at the finest key
def test_aci_is_updated_at_the_finest_scale_key_and_never_at_the_pooled_level(on, store):
    on.predict(REQUEST, "req-hier-e-0001")
    feedback_at(on, "req-hier-e-0001", 400.0)                            # far outside the shown range: a miss
    rows = state_rows(store)
    assert rows[aci_key(VERSION, FINEST)][1] == 1 and rows[aci_key(VERSION, FINEST)][0] < 0.2     # a miss lowers alpha_t
    assert aci_key(VERSION, POOLED_GROUP) not in rows
    assert [k for k, _ in store.v4_score_rows(VERSION, 10)] == [FINEST]
    on.predict(REQUEST, "req-hier-e-0002")
    assert logged(store, "req-hier-e-0002")["hier"]["scale_keys"][0] == FINEST


# ----------------------------------------------------------------------------------------------- (f) out of support
def test_an_out_of_support_request_uses_the_out_stratum_end_to_end(on, store):
    far = {**REQUEST, "patients_ahead": 500}
    response = on.predict(far, "req-hier-f-0001")
    assert any(w.startswith("patients_ahead = 500 is outside the range seen in training") for w in response["warnings"])
    off = logged(store, "req-hier-f-0001")
    assert off["hier"]["out_of_support"] is True and off["hier"]["scale_keys"] == level_keys(None, "New Wing", "General", True)["scale"]
    feedback_at(on, "req-hier-f-0001", 60.0, minutes=120)
    assert store.v4_groups(VERSION) == ["out|General|New Wing"]
    assert aci_key(VERSION, "out|General|New Wing") in state_rows(store)
    on.predict(REQUEST, "req-hier-f-0002")                              # an in-support request does not see the 'out' scores
    assert logged(store, "req-hier-f-0002")["hier"]["out_of_support"] is False
    calibrator = on._online_state_v4(False, force=True)[1]
    assert calibrator.n_group("out|General|New Wing") == calibrator.n_group("out|New Wing") == calibrator.n_group("out") == 1
    assert calibrator.n_group("in") == 0


# ----------------------------------------------------------------------------------------------- (g) model swap
def test_a_model_version_swap_gives_an_empty_hierarchy_state(on, store, deployed_model, tmp_path):
    on.predict(REQUEST, "req-hier-g-0001")
    feedback_at(on, "req-hier-g-0001", 90.0)
    assert all(VERSION in k for k in state_rows(store) if k.startswith(("bias:v4:", "aci:")))
    target = tmp_path / "swapped"
    shutil.copytree(deployed_model / "champion", target)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["version"] = "test-2"
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    swapped = make(store, target, tmp_path)
    swapped.predict(REQUEST, "req-hier-g-0002")
    off = logged(store, "req-hier-g-0002")
    assert off["log_offset"] == 0.0 and off["hier"]["per_level_n"] == [0, 0, 0]
    assert state_of(store, UNIT, "test-2") is None and state_of(store, UNIT)[1] == 1


# ----------------------------------------------------------------------------------------------- (h) atomic loop
def test_a_failing_level_fold_leaves_no_outcome_score_or_state(on, store, monkeypatch):
    on.predict(REQUEST, "req-hier-h-0001")
    original, calls = store._fold_offset_v4, []

    def failing(conn, version, **kwargs):
        calls.append(kwargs["unit"])
        if len(calls) == 2:
            raise RuntimeError("second level failed")
        return original(conn, version, **kwargs)

    monkeypatch.setattr(store, "_fold_offset_v4", failing)
    with pytest.raises(RuntimeError, match="second level"):
        feedback_at(on, "req-hier-h-0001", 33.0)
    monkeypatch.undo()
    assert calls == [WING, WD]
    assert store.counts()["outcomes"] == 0 and count(store, conformal_scores_v4) == 0
    assert state_rows(store) == {}                                       # the first fold, the wing bias, the ACI step: all rolled back
    assert feedback_at(on, "req-hier-h-0001", 33.0)["recorded"] is True      # and a retry works
    assert [state_of(store, k)[1] for k in (WING, WD, UNIT)] == [1, 1, 1]


# ----------------------------------------------------------------------------------------------- (i) missing / broken r file
@pytest.mark.parametrize("content", [None, "{not json", json.dumps({"r": 0.05}), json.dumps({"r": 0.0, "sigma": 0.1}),
                                     json.dumps({"r": 0.05, "sigma": -1}), json.dumps({"r": "x", "sigma": 0.1})])
def test_a_missing_or_broken_r_file_disables_the_hierarchy_without_raising(store, deployed_model, tmp_path, content):
    path = tmp_path / "broken.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    pipe = make(store, deployed_model / "champion", tmp_path, r_file=path)
    assert pipe.hier["enabled"] is False
    response = pipe.predict(REQUEST, "req-hier-i-0001")
    assert "hier" not in logged(store, "req-hier-i-0001") and response["range"]["high"] >= response["range"]["low"]
    feedback_at(pipe, "req-hier-i-0001", 30.0)
    assert not [k for k in state_rows(store) if k.startswith("bias:v4:") and ("unit:" in k or "wing:" in k)]


def test_the_shipped_config_is_disabled_and_the_v3_profile_never_reads_the_block(store, deployed_model, tmp_path):
    assert make(store, deployed_model / "champion", tmp_path, block="off").hier["enabled"] is False
    cfg = load_config(profile="v3")
    cfg["serving"]["cache_ttl_seconds"] = 0
    pipe = ServingPipeline(cfg, store, deployed_model / "champion")
    pipe.load()
    assert pipe.hier["enabled"] is False and pipe.predict(REQUEST, "req-hier-v3-0001")["model_version"] == VERSION
    assert store_module.offset_key(VERSION, UNIT) == f"bias:v4:{VERSION}:{UNIT}"


# ======================================================================================================================
# Amendment V4-4: C1 (duplicate-level rule, tested in tests/calibration/test_hierarchy.py) and C2 (total-move limiter)
# ======================================================================================================================
from opd.calibration.hierarchy import hierarchical_offset, split_residual  # noqa: E402
from opd.calibration.shrinkage import shrinkage_factor  # noqa: E402

R_DEC, SIGMA_DEC = 0.6546527859653201, 0.09109657769764047        # the declared constants (c = 3)
K1_DEC = 0.3956436                                                # r / (1 + r), by hand
B_DEC = 0.1081253                                                 # k(1) c sigma = 0.3956436 * 0.2732897, by hand (7 digits)
B_FULL = (1.0 / (1.0 + 1.0 / R_DEC)) * 3.0 * SIGMA_DEC             # the same number, full precision, for the <= B + 1e-9 checks


@pytest.fixture()
def declared(store, deployed_model, tmp_path):
    return make(store, deployed_model / "champion", tmp_path, r_file=write_r(tmp_path, r=R_DEC, sigma=SIGMA_DEC))


def test_c2_the_declared_bound_from_the_pipeline_constants(declared):
    assert declared.hier["r"] == R_DEC and declared.hier["sigma"] == SIGMA_DEC and declared.hier["c"] == 3.0
    assert shrinkage_factor(1, declared.hier["r"]) == pytest.approx(K1_DEC, abs=1e-6)
    assert shrinkage_factor(1, declared.hier["r"]) * declared.hier["c"] * declared.hier["sigma"] == pytest.approx(B_DEC, abs=1e-6)


def test_c2_one_zero_minute_feedback_on_an_empty_database_moves_the_total_offset_by_exactly_B(declared, store, capsys):
    """Before V4-4 the same feedback gave -0.3244 (three levels, each -k(1) c sigma). Now only the wing contributes (C1) and the
    total move is bounded by B (C2). Hand computation: the pull at n = 0 is clipped at c sigma = 0.2732897 at every level, so
    m = -0.2732897 and the wing's contribution is k(1) m = -0.1081253 (the wd and the unit hold the wing's rows: 0)."""
    before = declared.predict(REQUEST, "req-v44-c-0001")
    answer = feedback_at(declared, "req-v44-c-0001", 0.0)
    after = declared.predict(REQUEST, "req-v44-c-0002")
    total = logged(store, "req-v44-c-0002")["log_offset"]
    per_level = logged(store, "req-v44-c-0002")["hier"]["per_level_offsets"]
    e0, e1 = store.get_prediction("req-v44-c-0001")["estimate"], store.get_prediction("req-v44-c-0002")["estimate"]
    relative = (e1 - e0) / e0
    with capsys.disabled():
        print(f"\nV44_C_MEASURED: total log offset after one 0-minute feedback = {total:.6f}; total_offset_move = "
              f"{answer['total_offset_move']:.6f}; headline {e0:.4f} -> {e1:.4f} = {relative:+.4%}; "
              f"median {before['median']} -> {after['median']}")
    assert total == pytest.approx(-0.10811, abs=2e-5) and total == pytest.approx(-B_DEC, abs=1e-6)
    assert per_level[1:] == [0.0, 0.0] and per_level[0] == total
    assert answer["total_offset_move"] == pytest.approx(total, abs=1e-12)
    assert abs(relative) <= float(np.exp(1.25 * B_DEC)) - 1.0 + 1e-9         # (about 14.5%)
    # the two duplicate levels still learned: n = 1 and m = -c sigma at each
    for key in (WING, WD, UNIT):
        value, n = state_of(store, key)
        assert n == 1 and value == pytest.approx(-3 * SIGMA_DEC)


def test_c2_three_new_sites_in_one_wing_never_move_the_total_by_more_than_B(declared, store):
    moves = []
    for i, site in enumerate(["North", "South", "East"]):
        declared.predict({**REQUEST, "site": site}, f"req-v44-d-{i:04d}")
        moves.append(feedback_at(declared, f"req-v44-d-{i:04d}", 0.0)["total_offset_move"])
    assert all(abs(m) <= B_FULL + 1e-9 for m in moves), moves
    assert moves[0] == pytest.approx(-B_DEC, abs=1e-6)
    # second site: the wing (n 1 -> 2) and the unit (n 0 -> 1) would move the total by about -0.23: it is cut back to B
    assert moves[1] == pytest.approx(-B_FULL, abs=1e-9)
    assert all(m <= 0.0 for m in moves)
    assert [state_of(store, f"unit:{s}|New Wing|General", VERSION)[1] for s in ("North", "South", "East")] == [1, 1, 1]
    assert state_of(store, WING)[1] == 3 and state_of(store, WD)[1] == 3          # every level still counts every outcome


def test_c2_the_realised_total_move_is_what_the_next_prediction_sees(declared, store):
    """The reported ``total_offset_move`` is post minus pre total offset after limiting: the logged offsets of the requests
    before and after the feedback differ by exactly that."""
    declared.predict(REQUEST, "req-v44-r-0001")
    feedback_at(declared, "req-v44-r-0001", 0.0)
    declared.predict(REQUEST, "req-v44-r-0002")
    pre = logged(store, "req-v44-r-0002")["log_offset"]
    answer = feedback_at(declared, "req-v44-r-0002", 0.0)
    declared.predict(REQUEST, "req-v44-r-0003")
    post = logged(store, "req-v44-r-0003")["log_offset"]
    assert post - pre == pytest.approx(answer["total_offset_move"], abs=1e-9) and abs(answer["total_offset_move"]) <= B_FULL + 1e-9


# ----------------------------------------------------------------------------------------------- flag off: nothing new
def test_flag_off_feedback_response_and_rows_have_no_v44_additions(deployed_model, tmp_path):
    answers, rows = [], []
    for name, block in (("absent", "absent"), ("off", "off")):
        db = Store(f"sqlite:///{(tmp_path / (name + '.db')).as_posix()}")
        pipe = make(db, deployed_model / "champion", tmp_path, block=block)
        pipe.predict(REQUEST, "req-v44-e-0001")
        answers.append(feedback_at(pipe, "req-v44-e-0001", 0.0))
        rows.append({k: v for k, v in state_rows(db).items() if not k.startswith("bias:v4")})
    assert answers[0] == answers[1] and set(answers[0]) == {"request_id", "recorded", "error_minutes", "wing_correction_minutes"}
    assert rows[0] == rows[1]


# ----------------------------------------------------------------------------------------------- store-level checks
def hier_payload(store, version, keys, total_residual, *, with_limit=True, c=3.0):
    """What ``_v4_feedback_hier`` builds, from the same pure functions, for a store-only test."""
    states = store.v4_offset_state(version, keys)
    kappas = [1.0 / R_DEC] * len(keys)
    _, per_level = hierarchical_offset(states, keys, kappas)
    bound = c * SIGMA_DEC
    parts = [{"unit": key, "residual": res, "lam": 0.1, "bound": bound, **({"kappa": 1.0 / R_DEC} if with_limit else {})}
             for key, res in zip(keys, split_residual(total_residual, per_level), strict=True)]
    payload = {"model_version": version, "group": "g", "score": 0.0, "aci": None, "offset": None, "offsets": parts}
    if with_limit:
        payload["move_bound"] = shrinkage_factor(1, R_DEC) * bound
    return payload


def test_without_move_bound_the_store_folds_exactly_as_before(store):
    payload = hier_payload(store, "v-old", [WING, WD, UNIT], -5.0, with_limit=False)
    store.record_feedback("req-v44-s-0001", 0.0, wing="New Wing", error=0.0, lam=0.1, cap=10.0, score=0.0, v4=payload)
    assert "total_offset_move" not in payload and "offset_move_scale" not in payload
    for key in (WING, WD, UNIT):
        assert state_of(store, key, "v-old") == (pytest.approx(-3 * SIGMA_DEC), 1)     # three unscaled folds: -c sigma each


def test_the_limiter_scales_every_level_by_the_same_factor_and_n_still_grows(store):
    payload = hier_payload(store, "v-lim", [WING, WD, UNIT], -5.0)
    store.record_feedback("req-v44-s-0002", 0.0, wing="New Wing", error=0.0, lam=0.1, cap=10.0, score=0.0, v4=payload)
    # n = 0: nothing to carry over, so the scale is B / |t1| with t1 = -k(1) c sigma = -B exactly: no scaling at all
    assert payload["offset_move_scale"] == pytest.approx(1.0, abs=1e-9)
    assert payload["total_offset_move"] == pytest.approx(-B_DEC, abs=1e-6)
    # second outcome: wing 1 -> 2 and a brand-new unit; the unscaled total move is far above B
    payload = hier_payload(store, "v-lim", [WING, WD, "unit:Other|New Wing|General"], -5.0)
    store.record_feedback("req-v44-s-0003", 0.0, wing="New Wing", error=0.0, lam=0.1, cap=10.0, score=0.0, v4=payload)
    s = payload["offset_move_scale"]
    assert 0.0 < s < 1.0 and abs(payload["total_offset_move"]) <= B_FULL + 1e-9
    value_wing, n_wing = state_of(store, WING, "v-lim")
    # the wing's candidate: m = -0.2732897, w = max(0.1, 1/2) = 0.5, pull clipped at 0.2732897 -> -0.4099346; scaled by s
    assert n_wing == 2 and value_wing == pytest.approx(-0.2732897 + s * (-0.4099346 + 0.2732897), abs=1e-6)
    assert state_of(store, "unit:Other|New Wing|General", "v-lim")[1] == 1


# ----------------------------------------------------------------------------------------------- (f) steady state
def test_steady_state_converges_and_one_outlier_moves_the_total_by_at_most_B(store):
    version, keys = "v-steady", [WING, WD, UNIT]
    for i in range(200):
        payload = hier_payload(store, version, keys, 0.3)
        store.record_feedback(f"req-v44-f-{i:04d}", 10.0, wing="New Wing", error=0.0, lam=0.1, cap=10.0, score=0.0, v4=payload)
    states = store.v4_offset_state(version, keys)
    total, per_level = hierarchical_offset(states, keys, [1.0 / R_DEC] * 3)
    k = 200 * R_DEC / (200 * R_DEC + 1.0)                                  # 0.99242 by hand
    assert k == pytest.approx(0.99242, abs=1e-5)
    assert abs(total - 0.3 * k) <= 0.05 * 0.3 * k and per_level[1:] == [0.0, 0.0]
    payload = hier_payload(store, version, keys, 5.0)                       # one huge outlier
    store.record_feedback("req-v44-f-outlier", 10.0, wing="New Wing", error=0.0, lam=0.1, cap=10.0, score=0.0, v4=payload)
    assert 0.0 < payload["total_offset_move"] <= B_FULL + 1e-9
