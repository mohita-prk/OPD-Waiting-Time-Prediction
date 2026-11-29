"""V4 FINAL stage runner (cli/v4_final.py): exit codes, ordering, files-before-ledger, ledger event, headline sentence, no pooling,
section-11 labelling and determinism. Everything uses tiny invented frames and temporary ledgers: no sealed file is opened, no
real result file is written, and the real ledger is only read for the config/protocol comparison."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from helpers import make_synthetic_frame

from opd.cli import v4_dev as dev
from opd.cli import v4_final as final
from opd.config import load_config, project_root
from opd.data import nhamcs
from opd.evaluation import ledger

SMALL = {"max_iter": 20, "min_samples_leaf": 5, "max_leaf_nodes": 5}
SMALL_SYNTH = {"max_iter": 30, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15, "l2_regularization": 1.0}
PROTOCOL_TEXT = ("v4 protocol\nRegistered hash: recorded in results/evaluation/ledger.json (event x)\n## Amendment V4-1 (x)\n"
                 "## Amendment V4-2 (y)\n")
FROZEN_R = {"r": 0.6547, "file": "results/v4/shrinkage_r.json", "sha256": "r" * 64, "ledger_time_utc": "t"}
SYNTH_RECORD = {"months": [11, 12], "models": {
    "champion": {"n": 100, "mae": 8.5, "coverage": 0.80, "mean_width_min": 26.0, "underestimation_rate": 0.03},
    "v2_as_shipped": {"n": 100, "mae": 8.9, "coverage": 0.79, "mean_width_min": 26.6, "underestimation_rate": 0.04}}}


# ------------------------------------------------------------------------------------------------------ fake data
def fake_frame(n_hospitals=40, rows=70, seed=11, year=None, first_code=2000) -> pd.DataFrame:
    """Invented visits in the column layout of ``nhamcs.load_visits``. Nothing here resembles a real wait distribution."""
    rng = np.random.default_rng(seed)
    parts = []
    for h in range(n_hospitals):
        triage = rng.choice([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, np.nan], size=rows, p=[0.03, 0.1, 0.2, 0.3, 0.2, 0.12, 0.05])
        scale = 2.2 + rng.normal(0, 0.5) + 0.12 * np.nan_to_num(triage, nan=3)
        wait = np.exp(scale + rng.normal(0, 1.0, rows)).round().astype(int)
        code = first_code + h
        parts.append(pd.DataFrame({
            "hospital": code, "region": h % 4 + 1, "metro": h % 2 + 1, "month": h % 12 + 1,
            "weekday": rng.integers(1, 8, rows), "arrival_hour": rng.integers(0, 24, rows), "age": rng.integers(0, 90, rows),
            "sex": rng.integers(1, 3, rows), "ambulance": rng.choice([1.0, 2.0, np.nan], size=rows), "triage": triage,
            "injury": rng.choice([1.0, 2.0, np.nan], size=rows), "weight": 1.0, "wait_min": wait}))
    frame = pd.concat(parts, ignore_index=True)
    frame.insert(0, "record_id", [f"F{i:05d}" for i in range(len(frame))])
    frame["hospital_key"] = f"{year or 2019}:" + frame["hospital"].astype(str)
    if year:
        frame["hospital"] = frame["hospital_key"]            # as nhamcs.load_visits does for every year but 2019
    else:
        frame["hospital"] = frame["hospital"].astype("Int64")
    return frame


@pytest.fixture(scope="module")
def settings():
    s = copy.deepcopy(final.load_settings())
    s["native"]["models"]["hgb"].update(SMALL)
    s["candidates"]["by_dataset"]["nhamcs"]["hgb"].update(SMALL)
    s["candidates"]["by_dataset"]["clinic_synth_v2"]["hgb"].update(SMALL_SYNTH)
    s["evaluation"]["bootstrap"]["resamples"] = 100
    s["synth"]["bootstrap"]["resamples"] = 100
    s["calibration"]["mondrian"]["min_group_n"] = 30
    s["endpoints"]["group_min_n"] = 30
    e = s["exceedance"]
    e["hgb"] = {**e["hgb"], "max_iter": 20}
    e["native"]["models"]["hgb"].update(SMALL)
    e["bootstrap"] = {**e["bootstrap"], "reps": 100}
    e["min_group_n"] = 30
    return s


def tiny_cfg():
    cfg = load_config()
    cfg["model"]["hgb"].update(SMALL_SYNTH)
    cfg["features"]["use_calendar"] = False
    cfg["evaluation"].update({"first_test_month": 4, "last_test_month": 10, "select_until_month": 10, "final_test_month": 11})
    return cfg


class Exploding(pd.DataFrame):
    """A frame whose WAITTIME column raises when it is touched."""

    touched = False

    @property
    def _constructor(self):
        return Exploding

    def __getitem__(self, key):
        if key == "wait_min":
            Exploding.touched = True
            raise AssertionError("WAITTIME was read")
        return super().__getitem__(key)


class FakeBackend(final.Backend):
    def __init__(self, train=None, years=None, synth=None, old=None, mapping_error=None):
        self.train, self.years, self.synth, self.old, self.mapping_error = train, years or {}, synth, old, mapping_error
        self.calls = []

    def check_mapping(self, year):
        self.calls.append(("mapping", year))
        if self.mapping_error:
            raise nhamcs.MappingError(self.mapping_error)

    def nhamcs_development(self):
        self.calls.append(("development",))
        return self.train

    def nhamcs_year(self, year, root):
        self.calls.append(("year", year))
        return self.years[year]

    def synth_final(self, root):
        self.calls.append(("synth",))
        return self.synth

    def old_synthetic(self, root):
        self.calls.append(("old",))
        return self.old


# ------------------------------------------------------------------------------------------------- temporary project
def make_root(tmp_path, *, v42=True, freeze=True):
    root = tmp_path / "proj"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(PROTOCOL_TEXT, encoding="utf-8")
    (root / "src" / "opd" / "models").mkdir(parents=True)
    (root / "src" / "opd" / "models" / "m.py").write_text("x = 1\n", encoding="utf-8")
    (root / "results" / "v4" / "dev").mkdir(parents=True)
    (root / "results" / "v4" / "dev" / "dev_results.json").write_text('{"decision": "B0"}', encoding="utf-8")
    (root / "results" / "evaluation").mkdir(parents=True)
    (root / "results" / "evaluation" / "final_test_synthetic.json").write_text(json.dumps(SYNTH_RECORD), encoding="utf-8")
    protocol = ledger.file_sha256(root / "docs" / "EVALUATION_PROTOCOL_V4.md")
    ledger.append("protocol_registered", sha256_of_protocol="p" * 64, root=root)
    ledger.append("final_test_run", sha256_of_protocol="p" * 64, months_read=[11, 12], reason="synthetic: first run", root=root)
    ledger.append("protocol_registered_v4", sha256_of_protocol=protocol, root=root)
    ledger.append("protocol_amended", sha256_of_protocol=protocol, root=root, reason="Amendment V4-1 (x)")
    if v42:
        ledger.append("protocol_amended", sha256_of_protocol=protocol, root=root, reason="Amendment V4-2 (y)")
    if freeze:
        facts = {"stage": "v4_dev_selection", "dev_results_sha256": ledger.file_sha256(root / "results" / "v4" / "dev" / "dev_results.json"),
                 "frozen_tree_sha256": ledger.tree_sha256(root), "protocol_sha256": protocol}
        ledger.append("selection_frozen", sha256_of_protocol=protocol, sha256_frozen_tree=ledger.tree_sha256(root),
                      reason="V4 development selection frozen: " + json.dumps(facts, sort_keys=True), root=root)
    return root


def run_main(root, dataset, backend=None, settings=None, reason=None):
    argv = ["--dataset", dataset] + (["--rerun-reason", reason] if reason else [])
    return final.main(argv, root=root, backend=backend, settings=settings, frozen_r=FROZEN_R)


def events(root, name="v4_final_run"):
    return [e for e in ledger.read(root) if e["event"] == name]


# ----------------------------------------------------------------------------------------------- exit 2: the guards
def test_exit_2_without_a_v4_selection_frozen_entry(tmp_path, capsys):
    root = make_root(tmp_path, freeze=False)
    backend = FakeBackend()
    assert run_main(root, "nhamcs2022", backend) == 2
    assert "selection_frozen" in capsys.readouterr().err and backend.calls == []
    assert not (root / final.OUT_DIR).exists()
    # an old V3 selection_frozen entry is not a V4 selection
    ledger.append("selection_frozen", sha256_of_protocol="a" * 64, reason="real: deployed v2", root=root)
    assert run_main(root, "nhamcs2022", backend) == 2 and backend.calls == []


def test_exit_2_when_the_frozen_tree_changed(tmp_path, capsys):
    root = make_root(tmp_path)
    (root / "src" / "opd" / "models" / "m.py").write_text("x = 2\n", encoding="utf-8")
    backend = FakeBackend()
    assert run_main(root, "nhamcs2022", backend) == 2
    assert "frozen code/config/data tree" in capsys.readouterr().err and backend.calls == []


def test_exit_2_when_the_protocol_file_differs_from_the_latest_ledger_hash(tmp_path, capsys):
    root = make_root(tmp_path)
    (root / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(PROTOCOL_TEXT + "an edit after registration\n", encoding="utf-8")
    backend = FakeBackend()
    assert run_main(root, "nhamcs2022", backend) == 2
    assert "latest protocol_amended hash" in capsys.readouterr().err and backend.calls == []
    # an amendment recorded later (with the new hash) makes the file consistent again
    ledger.append("protocol_amended", sha256_of_protocol=ledger.file_sha256(root / "docs" / "EVALUATION_PROTOCOL_V4.md"), root=root,
                  reason="Amendment V4-2 (y) again")
    assert final.check_frozen(root)["protocol_sha256"] == ledger.file_sha256(root / "docs" / "EVALUATION_PROTOCOL_V4.md")


def test_exit_2_when_amendment_v4_2_is_not_recorded(tmp_path, capsys):
    root = make_root(tmp_path, v42=False)
    assert run_main(root, "nhamcs2022", FakeBackend()) == 2
    assert "Amendment V4-2 is not recorded" in capsys.readouterr().err


def test_exit_2_when_dev_results_changed_or_missing(tmp_path, capsys):
    root = make_root(tmp_path)
    path = root / "results" / "v4" / "dev" / "dev_results.json"
    path.write_text('{"decision": "C2"}', encoding="utf-8")
    assert run_main(root, "nhamcs2022", FakeBackend()) == 2
    assert "dev_results.json differs" in capsys.readouterr().err
    path.unlink()
    assert run_main(root, "nhamcs2022", FakeBackend()) == 2
    assert "is missing" in capsys.readouterr().err


def test_exit_2_when_the_frozen_r_does_not_match_its_ledger_record(tmp_path, settings, capsys):
    root = make_root(tmp_path)
    backend = FakeBackend(train=fake_frame(), years={2022: fake_frame(year=2022, first_code=5000)})
    code = final.main(["--dataset", "nhamcs2022"], root=root, backend=backend, settings=settings)      # no injected r: reads the ledger
    assert code == 2 and "is missing" in capsys.readouterr().err
    (root / "results" / "v4" / "shrinkage_r.json").write_text('{"r": 0.5}', encoding="utf-8")       # a file the ledger never recorded
    code = final.main(["--dataset", "nhamcs2022"], root=root, backend=backend, settings=settings)
    assert code == 2 and "shrinkage_r_frozen" in capsys.readouterr().err
    assert not (root / final.OUT_DIR).exists()


def test_exit_2_for_a_data_set_out_of_the_protocol_order(tmp_path, capsys):
    root = make_root(tmp_path)
    backend = FakeBackend()
    for dataset in ("nhamcs2021", "nhamcs2020", "synth_v2"):
        assert run_main(root, dataset, backend) == 2
        assert "out of the protocol order" in capsys.readouterr().err
    assert backend.calls == [] and not (root / final.OUT_DIR).exists()
    ledger.append("v4_final_run", sha256_of_protocol="a" * 64, details={"dataset": "nhamcs2022"}, root=root)
    assert run_main(root, "nhamcs2020", backend) == 2                                  # 2021 is still missing
    final.check_order(["nhamcs2021"], ledger.read(root))                               # but 2021 is now allowed
    final.check_order(["nhamcs2022", "nhamcs2021", "nhamcs2020", "synth_v2", final.NONREG], [])      # 'all' is in order
    assert final.expand("all") == ["nhamcs2022", "nhamcs2021", "nhamcs2020", "synth_v2", "nonregression"]


# --------------------------------------------------------------------------------------------------- exit 3: a rerun
@pytest.fixture(scope="module")
def year_run(settings, tmp_path_factory):
    """One full NHAMCS 2022 run through ``main`` on invented frames (the expensive part, shared by several tests)."""
    root = make_root(tmp_path_factory.mktemp("run2022"))
    backend = FakeBackend(train=fake_frame(), years={2022: fake_frame(n_hospitals=25, rows=50, seed=5, year=2022, first_code=7000)})
    seen = []
    original = ledger.append

    def watching(event, **kwargs):
        seen.append((event, (root / final.OUT_DIR / "nhamcs2022.json").exists(), (root / final.OUT_DIR / "nhamcs2022.md").exists()))
        return original(event, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ledger, "append", watching)
        code = run_main(root, "nhamcs2022", backend, settings)
    return {"root": root, "code": code, "backend": backend, "ledger_calls": seen}


def test_the_run_exits_0_writes_json_and_md_and_one_ledger_event(year_run):
    root = year_run["root"]
    assert year_run["code"] == 0
    assert sorted(p.name for p in (root / final.OUT_DIR).iterdir()) == ["nhamcs2022.json", "nhamcs2022.md"]
    assert len(events(year_run["root"])) == 1 and year_run["backend"].calls[0] == ("mapping", 2022)
    assert [c[0] for c in year_run["backend"].calls] == ["mapping", "development", "year"]       # the year is read once


def test_the_result_files_exist_before_the_ledger_event_is_appended(year_run):
    assert year_run["ledger_calls"] == [("v4_final_run", True, True)]


def test_the_ledger_event_records_the_run(year_run):
    root = year_run["root"]
    entry = events(root)[0]
    d = entry["details"]
    result = json.loads((root / final.OUT_DIR / "nhamcs2022.json").read_text(encoding="utf-8"))
    assert d["dataset"] == "nhamcs2022" and d["rows"] == result["data"]["n_rows"] == 25 * 50 and d["hospitals"] == 25
    assert d["result_file_sha256"] == ledger.file_sha256(root / final.OUT_DIR / "nhamcs2022.json")
    assert d["protocol_sha256"] == entry["sha256_of_protocol"] == ledger.file_sha256(root / "docs" / "EVALUATION_PROTOCOL_V4.md")
    assert d["frozen_tree_sha256"] == entry["sha256_frozen_tree"] == ledger.tree_sha256(root)
    assert set(d["source_sha256"]) == {f"src/opd/cli/{n}" for n in ("v4_dev.py", "v4_calibration_check.py", "v4_offset_replay.py",
                                                                    "v4_exceedance_check.py", "v4_final.py")}
    for rel, digest in d["source_sha256"].items():
        assert digest == ledger.file_sha256(project_root() / rel)
    assert d["source_sha256"] == final.source_sha256() == result["source_sha256"]
    assert "rerun_reason" not in d and entry["months_read"] == []


def test_the_result_says_literally_that_the_headline_decision_is_unchanged(year_run, capsys):
    root = year_run["root"]
    result = json.loads((root / final.OUT_DIR / "nhamcs2022.json").read_text(encoding="utf-8"))
    md = (root / final.OUT_DIR / "nhamcs2022.md").read_text(encoding="utf-8")
    sentence = ("The pre-registered headline decision (B0, 'no candidate adopted') is NOT changed by these final results "
                "(Amendment V4-2 (i)).")
    assert sentence in result["headline_decision"]["statement"] and sentence in md
    assert result["headline_decision"]["candidate"] == "B0" and result["headline_decision"]["adopted"] is False
    assert result["headline_decision"]["changed_by_final_results"] is False
    for banned in ("decision", "eligibility", "c1_as_is_checks"):
        assert banned not in result                                                  # no decision rule is applied to final data
    assert "REAL" in result["label"] and "US emergency departments" in result["label"] and "2022" in result["label"]
    for limit in final.LIMITS:
        assert limit in md                                                           # the section 1 limits are repeated


def test_the_result_reports_all_candidates_and_every_endpoint(year_run):
    result = json.loads((year_run["root"] / final.OUT_DIR / "nhamcs2022.json").read_text(encoding="utf-8"))
    assert set(result["table"]) == {"B0", "C1_asis", "C1", "C2", "C3", "C4"}
    for key, row in result["table"].items():
        assert {"mae_minutes", "underestimation", "marginal", "worst_group", "units", "width", "interval_score",
                "criteria_7_4"} <= set(row)
        if key != "B0":
            assert row["vs_B0"]["verdict"] in ("BETTER", "WORSE", "NO DETECTABLE DIFFERENCE")
        assert result["criteria_7_4"][key]["verdict"].startswith(("MET", "NOT MET"))
    m = result["metrics"]["C2"]
    assert m["by_true_wait_band"] and m["extra_slices"]["region"] and m["groups"] and m["units"]["n_hospitals"] == 25
    assert {k for k in result["secondary_offset_replay"]["table"]} == {"B0", "C1", "C2", "C3", "C4"}
    assert result["secondary_offset_replay"]["r"] == FROZEN_R["r"] and result["frozen_r"]["r"] == FROZEN_R["r"]
    thresholds = result["exceedance"]["thresholds"]
    assert {"gt_60", "gt_120"} <= set(thresholds)
    for key in ("gt_60", "gt_120"):
        assert thresholds[key]["brier"]["clamped"]["mean"] >= 0 and len(thresholds[key]["reliability_clamped"]) == 10
    md = (year_run["root"] / final.OUT_DIR / "nhamcs2022.md").read_text(encoding="utf-8")
    assert "S7" in md and "Reliability by decile" in md and "By region" in md and "By true-wait band" in md
    mae = result["table"]["B0"]["mae_minutes"]
    assert f"{mae['mean']:.2f} [{mae['ci_low']:.2f}, {mae['ci_high']:.2f}]" in md            # the numbers come from the JSON


def test_section_11_labels_a_slice_with_fewer_than_30_visits_as_insufficient_evidence(settings, tmp_path):
    year = fake_frame(n_hospitals=25, rows=50, seed=5, year=2022, first_code=7000)
    year.loc[year.index[:12], "triage"] = 7.0            # a triage level with 12 visits only
    year.loc[year.index[12:], "triage"] = year.loc[year.index[12:], "triage"].replace(7.0, 3.0)
    prepared = final.prepare_year_frame(year, 2022)
    fit = final.DevelopmentFit(fake_frame(), settings)
    result = final.evaluate_nhamcs_year(fit, prepared, settings, 0.6547, 2022)
    slices = {s["slice"]: s for s in result["metrics"]["B0"]["groups"]}
    assert slices["7"]["n"] == 12 and slices["7"]["note"] == "insufficient evidence (n < 30)"
    assert all(s["note"] == "" for k, s in slices.items() if s["n"] >= 100)
    md = final.render_md(final.finish(result, "nhamcs2022", _context(tmp_path), settings, ""))
    assert "insufficient evidence (n < 30)" in md and "| 7 | 12 |" in md


def _context(tmp_path):
    root = make_root(tmp_path / "ctx")
    return final.check_frozen(root)


def test_a_second_read_is_refused_with_exit_3_and_a_rerun_needs_a_reason(year_run, settings, capsys):
    root, backend = year_run["root"], year_run["backend"]
    before = ledger.ledger_path(root).read_bytes()
    calls = len(backend.calls)
    assert run_main(root, "nhamcs2022", backend, settings) == 3
    assert "already read" in capsys.readouterr().err
    assert ledger.ledger_path(root).read_bytes() == before and len(backend.calls) == calls          # nothing was read again
    assert run_main(root, "nhamcs2022", backend, settings, reason="   ") == 3                      # an empty reason is no reason


def test_exit_3_also_when_only_the_ledger_has_the_run_or_only_the_file_exists(tmp_path, capsys):
    root = make_root(tmp_path)
    ledger.append("v4_final_run", sha256_of_protocol="a" * 64, details={"dataset": "nhamcs2022"}, root=root)
    assert run_main(root, "nhamcs2022", FakeBackend()) == 3
    root2 = make_root(tmp_path / "other")
    (root2 / final.OUT_DIR).mkdir(parents=True)
    (root2 / final.OUT_DIR / "nhamcs2022.json").write_text("{}", encoding="utf-8")
    assert run_main(root2, "nhamcs2022", FakeBackend()) == 3
    assert "refused" in capsys.readouterr().err


def test_a_rerun_with_a_reason_moves_the_old_files_aside_and_logs_the_reason(settings, tmp_path_factory):
    root = make_root(tmp_path_factory.mktemp("rerun"))
    backend = FakeBackend(train=fake_frame(n_hospitals=30, rows=60), years={2022: fake_frame(n_hospitals=20, rows=50, seed=6, year=2022, first_code=7000)})
    assert run_main(root, "nhamcs2022", backend, settings) == 0
    first = (root / final.OUT_DIR / "nhamcs2022.json").read_bytes()
    assert run_main(root, "nhamcs2022", backend, settings, reason="the disk was full during the first run") == 0
    names = sorted(p.name for p in (root / final.OUT_DIR).iterdir())
    assert names == ["nhamcs2022.json", "nhamcs2022.md", "nhamcs2022.superseded_1.json", "nhamcs2022.superseded_1.md"]
    assert (root / final.OUT_DIR / "nhamcs2022.superseded_1.json").read_bytes() == first          # the first result is kept
    runs = events(root)
    assert [e["details"]["dataset"] for e in runs] == ["nhamcs2022", "nhamcs2022#rerun1"]         # the ledger allows one event per name
    assert runs[1]["details"]["rerun_reason"] == "the disk was full during the first run" and runs[1]["details"]["rerun_of"] == "nhamcs2022"
    assert "rerun: the disk was full" in runs[1]["reason"]
    result = json.loads((root / final.OUT_DIR / "nhamcs2022.json").read_text(encoding="utf-8"))
    assert result["rerun_reason"] == "the disk was full during the first run"
    assert "RERUN" in (root / final.OUT_DIR / "nhamcs2022.md").read_text(encoding="utf-8")
    final.check_order(["nhamcs2021"], ledger.read(root))                                           # a rerun does not break the order


# ------------------------------------------------------------------------------- exit 4: mapping, before WAITTIME
def test_exit_4_on_a_mapping_mismatch_before_waittime_is_read(tmp_path, settings, capsys):
    root = make_root(tmp_path)
    Exploding.touched = False
    exploding = Exploding(fake_frame(n_hospitals=3, rows=5, year=2022))
    backend = FakeBackend(train=fake_frame(), years={2022: exploding}, mapping_error="HOSPCODE: dictionary has columns 546-548")
    assert run_main(root, "nhamcs2022", backend, settings) == 4
    err = capsys.readouterr().err
    assert "does not match" not in err or "HOSPCODE" in err
    assert "Stopped before WAITTIME was read" in err
    assert backend.calls == [("mapping", 2022)] and Exploding.touched is False             # no frame was even requested
    assert not (root / final.OUT_DIR).exists() and events(root) == []


def test_the_real_loader_stops_on_a_shifted_dictionary_before_any_data_value_is_read(tmp_path, monkeypatch, capsys):
    from nhamcs_fakes import dictionary_text, write_year

    base = tmp_path / "data_nhamcs"
    base.mkdir()
    # the dictionary moves HOSPCODE by one column; a data file exists, but reading it would raise
    write_year(base, 2022, dictionary=dictionary_text(2022, shift={"HOSPCODE": 1}))
    monkeypatch.setenv("OPD_NHAMCS_DIR", str(base))

    def explode(*args, **kwargs):
        raise AssertionError("a data value was read")

    monkeypatch.setattr(nhamcs, "_load_raw_cached", explode)
    monkeypatch.setattr(pd, "read_fwf", explode)
    root = make_root(tmp_path)
    code = final.main(["--dataset", "nhamcs2022"], root=root, settings={}, frozen_r=FROZEN_R)        # the default Backend, real loader
    assert code == 4 and "HOSPCODE" in capsys.readouterr().err
    assert not (root / final.OUT_DIR).exists() and events(root) == []


def test_exit_5_when_a_data_file_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPD_NHAMCS_DIR", str(tmp_path / "nowhere"))
    root = make_root(tmp_path)
    assert final.main(["--dataset", "nhamcs2022"], root=root, settings={}, frozen_r=FROZEN_R) == 5
    assert "not on this machine" in capsys.readouterr().err and events(root) == []


def test_the_guard_refuses_a_frame_that_is_not_the_requested_year(settings):
    wrong = fake_frame(n_hospitals=3, rows=5, year=2021)
    with pytest.raises(final.Refused) as refused:
        final.prepare_year_frame(wrong, 2022)
    assert refused.value.code == 6
    ok = final.prepare_year_frame(fake_frame(n_hospitals=3, rows=5, year=2022, first_code=77), 2022)
    assert sorted(ok["hospital"].unique()) == [77, 78, 79] and ok["hospital_key"].iloc[0] == "2022:77"


# -------------------------------------------------------------------------- the same code path, determinism, no pooling
def test_the_2019_fits_equal_the_v4_dev_cross_conformal_inputs(settings):
    train, test = fake_frame(), final.prepare_year_frame(fake_frame(n_hospitals=10, rows=40, seed=3, year=2022, first_code=7000), 2022)
    fit = final.DevelopmentFit(train, settings)
    fns = dev.nhamcs_fit_fns(settings)
    for kind in ("B0", "C3"):
        ours = fit.raw(kind, test)
        theirs = dev.cross_conformal_raw(train, test, fns[kind], settings)
        for key in ("cal", "cal_y", "cal_group", "test"):
            assert np.array_equal(ours[key], theirs[key])
        assert fit.raw(kind, test)["cal"] is ours["cal"]                          # fitted once, reused for every year


def test_the_evaluation_is_deterministic(settings):
    train = fake_frame(n_hospitals=30, rows=60)
    year = final.prepare_year_frame(fake_frame(n_hospitals=15, rows=50, seed=8, year=2021, first_code=7000), 2021)
    a = final.evaluate_nhamcs_year(final.DevelopmentFit(train, settings), year, settings, 0.6547, 2021)
    b = final.evaluate_nhamcs_year(final.DevelopmentFit(train, settings), year, settings, 0.6547, 2021)
    assert json.dumps(final.nn._plain(a), sort_keys=True) == json.dumps(final.nn._plain(b), sort_keys=True)


def test_2020_is_reported_separately_and_never_pooled_with_2021_and_2022(settings, tmp_path_factory):
    root = make_root(tmp_path_factory.mktemp("years"))
    train = fake_frame(n_hospitals=30, rows=60)
    backend = FakeBackend(train=train, years={y: fake_frame(n_hospitals=12, rows=50, seed=y, year=y, first_code=7000)
                                              for y in (2022, 2021, 2020)})
    for name in ("nhamcs2022", "nhamcs2021", "nhamcs2020"):
        assert run_main(root, name, backend, settings) == 0
    names = sorted(p.name for p in (root / final.OUT_DIR).iterdir())
    assert names == ["nhamcs2020.json", "nhamcs2020.md", "nhamcs2021.json", "nhamcs2021.md", "nhamcs2022.json", "nhamcs2022.md"]
    assert not any("pool" in n or "all" in n for n in names)
    r20 = json.loads((root / final.OUT_DIR / "nhamcs2020.json").read_text(encoding="utf-8"))
    assert r20["pooling"]["pooled_with_other_years"] is False and "never pooled" in r20["pooling"]["statement"]
    assert "COVID" in r20["role"] and "never pooled" in (root / final.OUT_DIR / "nhamcs2020.md").read_text(encoding="utf-8")
    for year in (2022, 2021):
        assert json.loads((root / final.OUT_DIR / f"nhamcs{year}.json").read_text(encoding="utf-8"))["data"]["n_hospitals"] == 12
    assert [e["details"]["dataset"] for e in events(root)] == ["nhamcs2022", "nhamcs2021", "nhamcs2020"]
    assert [c for c in backend.calls if c[0] == "year"] == [("year", 2022), ("year", 2021), ("year", 2020)]     # each year read once
    assert sum(1 for c in backend.calls if c == ("development",)) == 3        # separate invocations; one per call (cached within 'all')


# ------------------------------------------------------------------------------------------------- synthetic and old set
@pytest.fixture(scope="module")
def synth_data():
    return make_synthetic_frame(n=2600, months=12), tiny_cfg()


def test_synth_v2_windows_11_and_12_with_every_candidate(settings, synth_data, tmp_path):
    frame, cfg = synth_data
    result = final.evaluate_synth_final(frame, cfg, settings)
    assert result["data"]["test_months"] == [11, 12] and len(result["data"]["windows"]) == 2
    assert result["data"]["windows"][0].endswith("-11") and result["data"]["windows"][1].endswith("-12")
    assert set(result["table"]) == {"B0", "C1_asis", "C1", "C2", "C3", "C4", "PHYSICS"}
    assert set(result["secondary_aci_table"]) == {"B0", "C1", "C2", "C3", "C4"}
    assert set(result["block_sensitivity_vs_B0"]["C2"]["runs"]) == {"1", "3", "7"}
    months = pd.to_datetime(frame["date"]).dt.month
    assert result["data"]["n_test_rows"] == int(months.isin([11, 12]).sum())
    assert "SYNTHETIC" in result["label"] and result["kind"] == "SYNTHETIC" and result["data"]["queue_features"] is True
    assert "decision" not in result and "eligibility" not in result
    md = final.render_md(final.finish(result, "synth_v2", _context(tmp_path), settings, ""))
    assert "SYNTHETIC" in md and "NOT changed by these final results" in md and "verdict" in md


def test_synth_v2_is_read_through_main_and_logs_months_11_and_12(settings, synth_data, tmp_path):
    root = make_root(tmp_path)
    ledger.append("v4_final_run", sha256_of_protocol="a" * 64, details={"dataset": "nhamcs2022"}, root=root)
    ledger.append("v4_final_run", sha256_of_protocol="a" * 64, details={"dataset": "nhamcs2021"}, root=root)
    ledger.append("v4_final_run", sha256_of_protocol="a" * 64, details={"dataset": "nhamcs2020"}, root=root)
    backend = FakeBackend(synth=synth_data)
    assert run_main(root, "synth_v2", backend, settings) == 0
    entry = events(root)[-1]
    assert entry["details"]["dataset"] == "synth_v2" and entry["months_read"] == [11, 12] and entry["details"]["hospitals"] is None
    assert (root / final.OUT_DIR / "synth_v2.json").is_file() and (root / final.OUT_DIR / "synth_v2.md").is_file()
    assert backend.calls == [("synth",)]


def test_the_real_synth_backend_needs_the_registered_v4_protocol(tmp_path):
    with pytest.raises(ledger.FinalAccessError):
        final.Backend().synth_final(tmp_path)                                  # an empty ledger: refused before any file is opened


def test_non_regression_compares_factually_with_the_recorded_v3_result_and_is_never_a_selection(settings, synth_data, tmp_path, capsys):
    root = make_root(tmp_path)
    assert run_main(root, "nonregression", FakeBackend(old=synth_data), settings) == 0          # not part of the protocol order
    entry = events(root, "non_regression_run")[-1]
    assert entry["details"]["dataset"] == final.NONREG_DATASET and entry["months_read"] == [11, 12]
    assert events(root) == []                                                   # not a v4_final_run
    result = json.loads((root / final.OUT_DIR / "nonregression.json").read_text(encoding="utf-8"))
    assert result["data"]["already_read_in_v3"] is True and result["data"]["v3_final_test_run_ledger_entries_for_synthetic"] == 1
    assert set(result["metrics"]) == {"C1_asis", "C1"}
    comp = result["comparison_with_v3_record"]["C1_asis_vs_V3_v2_as_shipped"]
    assert comp["v3_recorded"]["mae"] == 8.9 and comp["difference_v4_minus_v3"]["mae"] == pytest.approx(comp["v4"]["mae"] - 8.9)
    assert comp["same_rows"] is False                                           # the invented record has 100 rows
    assert result["v3_record_sha256"] == ledger.file_sha256(root / "results" / "evaluation" / "final_test_synthetic.json")
    md = (root / final.OUT_DIR / "nonregression.md").read_text(encoding="utf-8")
    assert "NOT changed by these final results" in md and "already read in V3" in md and "SYNTHETIC" in md
    assert run_main(root, "nonregression", FakeBackend(old=synth_data), settings) == 3          # once only, too
    assert "decision" not in result and "eligibility" not in result


def test_all_runs_the_four_data_sets_in_order_then_the_non_regression_run(settings, tmp_path, monkeypatch):
    root = make_root(tmp_path)
    order = []

    def recording(name, rt, context, rerun_reason=""):
        order.append(name)
        return {"dataset": name}

    monkeypatch.setattr(final, "run_dataset", recording)
    assert run_main(root, "all", FakeBackend(), settings) == 0
    assert order == ["nhamcs2022", "nhamcs2021", "nhamcs2020", "synth_v2", "nonregression"]


def test_the_module_never_names_a_sealed_year_as_a_literal_load_call():
    source = (project_root() / "src" / "opd" / "cli" / "v4_final.py").read_text(encoding="utf-8")
    assert "load_visits(year=2020" not in source and "load_visits(year=2021" not in source and "load_visits(year=2022" not in source
    assert "stage=\"final\"" in source and "stage=\"development\"" in source


# ------------------------------------------------------------------------------------------------------------- dry run
DRY = "DRY RUN: development data used as a stand-in; not a final result; leakage possible (the model was fitted on the same hospitals)"


def dry_main(root, dataset, backend=None, settings=None):
    return final.main(["--dataset", dataset, "--dry-run"], root=root, backend=backend, settings=settings, frozen_r=FROZEN_R)


@pytest.fixture(scope="module")
def dry_nhamcs(settings, tmp_path_factory):
    root = make_root(tmp_path_factory.mktemp("dry"))
    before = ledger.ledger_path(root).read_bytes()
    stand_in = fake_frame(n_hospitals=20, rows=50, seed=5)               # 2019 style: hospital key 2019:CODE
    backend = FakeBackend(train=fake_frame(n_hospitals=30, rows=60), years={2019: stand_in})
    code = dry_main(root, "nhamcs2022", backend, settings)
    return {"root": root, "before": before, "code": code, "backend": backend}


def test_a_dry_run_writes_only_to_final_dryrun_and_never_to_results_v4_final(dry_nhamcs):
    root = dry_nhamcs["root"]
    assert dry_nhamcs["code"] == 0
    assert not (root / final.OUT_DIR).exists()
    assert sorted(p.name for p in (root / final.DRYRUN_DIR).iterdir()) == ["nhamcs2022.json", "nhamcs2022.md"]
    assert final.DRYRUN_DIR == "results/v4/final_dryrun" and final.OUT_DIR == "results/v4/final"


def test_a_dry_run_never_appends_to_the_ledger_and_leaves_no_exit_3_marker(dry_nhamcs, settings):
    root = dry_nhamcs["root"]
    assert ledger.ledger_path(root).read_bytes() == dry_nhamcs["before"]
    assert events(root) == [] and events(root, "non_regression_run") == []
    final.check_not_run(["nhamcs2022"], root, "")                              # a real run would still be allowed afterwards
    code = final.main(["--dataset", "nhamcs2022", "--dry-run"], root=root, backend=dry_nhamcs["backend"], settings=settings,
                      frozen_r=FROZEN_R)
    assert code == 0                                                           # and a second dry run is not refused with exit 3


def test_a_dry_run_labels_every_output_and_uses_the_2019_stand_in_year(dry_nhamcs):
    root = dry_nhamcs["root"]
    result = json.loads((root / final.DRYRUN_DIR / "nhamcs2022.json").read_text(encoding="utf-8"))
    md = (root / final.DRYRUN_DIR / "nhamcs2022.md").read_text(encoding="utf-8")
    assert result["dry_run"] == DRY and result["label"].startswith(DRY) and DRY in md and md.startswith(f"# {DRY}")
    assert DRY in result["notes"] and "DRY RUN" in result["role"]
    assert {c for c in dry_nhamcs["backend"].calls if c[0] == "year"} == {("year", 2019)}        # never 2022
    assert ("mapping", 2019) in dry_nhamcs["backend"].calls and ("mapping", 2022) not in dry_nhamcs["backend"].calls
    assert result["data"]["year"] == 2019 and result["data"]["n_hospitals"] == 20
    assert set(result["table"]) == {"B0", "C1_asis", "C1", "C2", "C3", "C4"} and result["exceedance"]["thresholds"]["gt_60"]


def test_a_dry_run_skips_the_order_guard_but_keeps_the_exit_2_guards(tmp_path, settings, capsys):
    root = make_root(tmp_path)
    backend = FakeBackend(train=fake_frame(n_hospitals=30, rows=60), years={2019: fake_frame(n_hospitals=12, rows=40, seed=4)})
    assert dry_main(root, "nhamcs2020", backend, settings) == 0               # 2020 first: the real run would be refused (order)
    assert final.main(["--dataset", "nhamcs2020"], root=root, backend=backend, settings=settings, frozen_r=FROZEN_R) == 2
    assert "out of the protocol order" in capsys.readouterr().err
    (root / "src" / "opd" / "models" / "m.py").write_text("x = 2\n", encoding="utf-8")            # tree hash changed
    assert dry_main(root, "nhamcs2020", backend, settings) == 2 and "frozen code/config/data tree" in capsys.readouterr().err
    root2 = make_root(tmp_path / "p")
    (root2 / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(PROTOCOL_TEXT + "edit\n", encoding="utf-8")
    assert dry_main(root2, "nhamcs2020", backend, settings) == 2 and "latest protocol_amended hash" in capsys.readouterr().err
    root3 = make_root(tmp_path / "q")
    (root3 / "results" / "v4" / "dev" / "dev_results.json").write_text("{}", encoding="utf-8")
    assert dry_main(root3, "nhamcs2020", backend, settings) == 2 and "dev_results.json differs" in capsys.readouterr().err
    for r in (root, root2, root3):
        assert events(r) == []


def test_the_sealed_guard_refuses_other_years_and_restores_the_loader(monkeypatch):
    original_paths = nhamcs.paths
    calls = []
    monkeypatch.setattr(nhamcs, "load_visits", lambda *a, **k: calls.append(k) or "frame")
    stub = nhamcs.load_visits
    with final.sealed_guard():
        for year in (2020, 2021, 2022):
            with pytest.raises(PermissionError, match="sealed"):
                nhamcs.paths(year)
            with pytest.raises(PermissionError):
                nhamcs.load_visits(year=year, stage="development")
            with pytest.raises(PermissionError):
                nhamcs.layout(year)                                           # reaches paths(): refused before any file is opened
        with pytest.raises(PermissionError):
            nhamcs.load_visits(year=2019, stage="final")
        assert nhamcs.paths(2019)[2].name == "ed2019" and nhamcs.load_visits(year=2019, stage="development") == "frame"
    assert calls == [{"year": 2019, "stage": "development"}]
    assert nhamcs.paths is original_paths and nhamcs.load_visits is stub          # both restored


def test_the_dry_run_backend_asks_for_2019_whatever_year_is_requested(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(nhamcs, "load_visits", lambda *a, **k: calls.append(k) or pd.DataFrame())
    monkeypatch.setattr(nhamcs, "verify_mapping", lambda year: calls.append({"mapping": year}))
    backend = final.DryRunBackend()
    with final.sealed_guard():
        for year in (2022, 2021, 2020):
            backend.check_mapping(year)
            backend.nhamcs_year(year, tmp_path)
        backend.nhamcs_development()
    assert {k.get("year") for k in calls if "year" in k} == {2019} and {k["mapping"] for k in calls if "mapping" in k} == {2019}
    assert all(k.get("stage") == "development" for k in calls if "year" in k)


def test_a_dry_run_that_reaches_a_sealed_year_exits_2_without_writing(tmp_path, settings, capsys):
    root = make_root(tmp_path)

    class Leaky(FakeBackend):
        def nhamcs_year(self, year, root):
            return nhamcs.load_visits(year=2022, stage="development")

    assert dry_main(root, "nhamcs2022", Leaky(train=fake_frame(n_hospitals=30, rows=60)), settings) == 2
    assert "refused" in capsys.readouterr().err
    assert not (root / final.OUT_DIR).exists() and not (root / final.DRYRUN_DIR).exists() and events(root) == []


def test_the_dry_run_of_synth_v2_uses_windows_9_and_10_and_refuses_months_11_12(settings, tmp_path):
    root = make_root(tmp_path)
    frame10, cfg = make_synthetic_frame(n=2200, months=10), tiny_cfg()
    assert dry_main(root, "synth_v2", FakeBackend(synth=(frame10, cfg)), settings) == 0
    result = json.loads((root / final.DRYRUN_DIR / "synth_v2.json").read_text(encoding="utf-8"))
    assert result["data"]["test_months"] == [9, 10] and result["data"]["final_months_read"] is False
    assert [w[-2:] for w in result["data"]["windows"]] == ["09", "10"] and result["dry_run"] == DRY
    assert not (root / final.OUT_DIR).exists() and events(root) == []
    frame12 = make_synthetic_frame(n=2200, months=12)
    with pytest.raises(final.Refused) as refused:
        final.evaluate_synth_final(frame12, cfg, settings, dry_run=True)
    assert refused.value.code == 6
    assert dry_main(root, "synth_v2", FakeBackend(synth=(frame12, cfg)), settings) == 6


def test_the_real_dry_run_synth_backend_reads_the_development_stage_only():
    source = (project_root() / "src" / "opd" / "cli" / "v4_final.py").read_text(encoding="utf-8")
    assert 'load_dataset("synthetic_v2", root, stage="development")' in source


def test_the_dry_run_of_the_non_regression_run_logs_nothing(settings, synth_data, tmp_path):
    root = make_root(tmp_path)
    before = ledger.ledger_path(root).read_bytes()
    assert dry_main(root, "nonregression", FakeBackend(old=synth_data), settings) == 0
    assert ledger.ledger_path(root).read_bytes() == before
    result = json.loads((root / final.DRYRUN_DIR / "nonregression.json").read_text(encoding="utf-8"))
    assert result["dry_run"] == DRY and not (root / final.OUT_DIR).exists()
    code = final.main(["--dataset", "nonregression"], root=root, backend=FakeBackend(old=synth_data), settings=settings,
                      frozen_r=FROZEN_R)
    assert code == 0                                                           # the real non-regression run is still possible
