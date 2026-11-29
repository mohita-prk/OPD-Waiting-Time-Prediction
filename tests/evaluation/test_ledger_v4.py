"""V4 ledger events: new events, guards, and the promise that old entries never change."""

import json

import pytest

from opd.evaluation import ledger

H = "a" * 64


def test_all_old_events_and_the_new_ones_are_known():
    assert ledger.EVENTS[:5] == ("protocol_registered", "protocol_amended", "synthetic_data_registered",
                                 "selection_frozen", "final_test_run")
    assert set(ledger.EVENTS[5:]) == {"dataset_registered", "external_data_sealed", "non_regression_run",
                                      "v4_final_run", "protocol_registered_v4", "shrinkage_r_frozen"}


def test_old_entries_are_byte_identical_after_v4_appends(tmp_path):
    ledger.append("protocol_registered", sha256_of_protocol=H, root=tmp_path)
    ledger.append("final_test_run", sha256_of_protocol=H, sha256_frozen_tree="b" * 64, months_read=[11, 12], root=tmp_path)
    before = ledger.ledger_path(tmp_path).read_text(encoding="utf-8")
    old = json.loads(before)
    ledger.append("dataset_registered", sha256_of_protocol=H, details={"dataset": "synthetic_v2"}, root=tmp_path)
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    after = json.loads(ledger.ledger_path(tmp_path).read_text(encoding="utf-8"))
    assert after[:2] == old
    assert [json.dumps(e, sort_keys=True) for e in after[:2]] == [json.dumps(e, sort_keys=True) for e in old]
    assert "details" not in after[0] and after[2]["details"] == {"dataset": "synthetic_v2"}
    # the file written for the old entries alone is the same text as before, up to the closing bracket
    assert before.rstrip("\n").rstrip("]").rstrip("\n") in ledger.ledger_path(tmp_path).read_text(encoding="utf-8")


def test_old_events_still_refuse_details_and_new_events_need_a_hash(tmp_path):
    with pytest.raises(ValueError):
        ledger.append("selection_frozen", sha256_of_protocol=H, details={"x": 1}, root=tmp_path)
    for event in ("dataset_registered", "external_data_sealed", "protocol_registered_v4"):
        with pytest.raises(ValueError):
            ledger.append(event, sha256_of_protocol="", root=tmp_path)
    assert ledger.read(tmp_path) == []


def test_runs_need_the_v4_protocol_first_and_final_sets_are_read_once(tmp_path):
    for event in ("non_regression_run", "v4_final_run"):
        with pytest.raises(ValueError, match="protocol_registered_v4"):
            ledger.append(event, sha256_of_protocol=H, details={"dataset": "nhamcs2022"}, root=tmp_path)
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    ledger.append("non_regression_run", sha256_of_protocol=H, details={"dataset": "synthetic"}, root=tmp_path)
    ledger.append("non_regression_run", sha256_of_protocol=H, details={"dataset": "synthetic"}, root=tmp_path)
    ledger.append("v4_final_run", sha256_of_protocol=H, details={"dataset": "nhamcs2022"}, root=tmp_path)
    ledger.append("v4_final_run", sha256_of_protocol=H, details={"dataset": "nhamcs2021"}, root=tmp_path)
    with pytest.raises(ValueError, match="already read"):
        ledger.append("v4_final_run", sha256_of_protocol=H, details={"dataset": "nhamcs2022"}, root=tmp_path)
    with pytest.raises(ValueError, match="once per data set|dataset"):
        ledger.append("v4_final_run", sha256_of_protocol=H, root=tmp_path)
    with pytest.raises(ValueError, match="already in the ledger"):
        ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    assert len(ledger.read(tmp_path)) == 5


def test_external_data_sealed_does_not_need_the_v4_protocol(tmp_path):
    entry = ledger.append("external_data_sealed", sha256_of_protocol=H, details={"year": 2022, "waittime_summarised": False},
                          root=tmp_path)
    assert entry["details"]["year"] == 2022 and ledger.has_event("external_data_sealed", tmp_path)


def test_final_access_guard(tmp_path):
    with pytest.raises(ledger.FinalAccessError, match="stage"):
        ledger.require_final_access("x", "development", tmp_path)
    with pytest.raises(ledger.FinalAccessError, match="protocol_registered_v4"):
        ledger.require_final_access("x", "final", tmp_path)
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    ledger.require_final_access("x", "final", tmp_path)
    with pytest.raises(ledger.FinalAccessError):
        ledger.require_final_access("x", "development", tmp_path)


def test_the_real_ledger_is_not_touched_by_these_tests(tmp_path):
    assert ledger.ledger_path(tmp_path) != ledger.ledger_path()


# ---- register_v4 (uses temp folders only) ---------------------------------------------------------------------

def _make_docs(root, ready=True):
    docs = root / "docs"
    docs.mkdir()
    (docs / "EVALUATION_PROTOCOL_V4.md").write_text(
        "v4\n" + ("Registered hash: recorded in results/evaluation/ledger.json (event x)\n" if ready else ""), encoding="utf-8")
    (docs / "EVALUATION_PROTOCOL.md").write_text("old\n## Amendment 3 (x)\n", encoding="utf-8")


def test_register_v4_appends_amendment_then_registration_and_only_once(tmp_path):
    from opd.cli import register_v4

    root, base = tmp_path / "repo", tmp_path / "base"
    root.mkdir()
    (base / ".git").mkdir(parents=True)
    (base / ".git" / "x").write_text("ignored", encoding="utf-8")
    (base / "a.txt").write_text("a", encoding="utf-8")
    _make_docs(root)
    result = register_v4.register(root=root, base_folder=base)
    events = ledger.read(root)
    assert [e["event"] for e in events] == ["protocol_amended", "protocol_registered_v4"]
    assert events[1]["sha256_of_protocol"] == ledger.file_sha256(root / "docs" / "EVALUATION_PROTOCOL_V4.md")
    assert events[0]["sha256_of_protocol"] == ledger.file_sha256(root / "docs" / "EVALUATION_PROTOCOL.md")
    assert result["base_folder"]["files"] == 1 and result["base_folder"]["matches_recorded"] is False
    assert (base / "a.txt").read_text(encoding="utf-8") == "a" and sorted(p.name for p in base.iterdir()) == [".git", "a.txt"]
    with pytest.raises(SystemExit, match="already in the ledger"):
        register_v4.register(root=root, base_folder=base)


def test_register_v4_refuses_unfinished_documents(tmp_path):
    from opd.cli import register_v4

    with pytest.raises(SystemExit, match="must exist"):
        register_v4.register(root=tmp_path)
    _make_docs(tmp_path, ready=False)
    with pytest.raises(SystemExit, match="not final"):
        register_v4.register(root=tmp_path)
    assert ledger.read(tmp_path) == []


# ---- Amendment V4-1 recording ---------------------------------------------------------------------------------

AMENDMENT_TEXT = ("v4\nRegistered hash: recorded in results/evaluation/ledger.json (event x)\n## Amendment V4-1 (x)\n"
                  "Ledger event protocol_amended (Amendment V4-1): written by the implementer after this text is final.\n")


def test_register_amendment_v4_1_appends_one_event_and_keeps_the_old_text_as_a_prefix(tmp_path):
    from opd.cli import register_v4

    _make_docs(tmp_path)
    (tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(AMENDMENT_TEXT, encoding="utf-8")
    ledger.append("protocol_amended", sha256_of_protocol=H, root=tmp_path)
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    before = ledger.ledger_path(tmp_path).read_bytes()
    result = register_v4.register_amendment_v4_1(root=tmp_path)
    after = ledger.ledger_path(tmp_path).read_bytes()
    assert result["prefix_identical"] is True and after.startswith(before.rstrip()[:-1].rstrip())
    assert result["entries_before"] == 2 and result["entries_after"] == 3
    last = ledger.read(tmp_path)[-1]
    assert last["event"] == "protocol_amended" and "Amendment V4-1" in last["reason"]
    assert last["sha256_of_protocol"] == ledger.file_sha256(tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md")
    assert ledger.read(tmp_path)[:2] == json.loads(before)
    with pytest.raises(SystemExit, match="already in the ledger"):
        register_v4.register_amendment_v4_1(root=tmp_path)


def test_register_amendment_v4_1_refuses_without_final_text_or_registration(tmp_path):
    from opd.cli import register_v4

    _make_docs(tmp_path)
    with pytest.raises(SystemExit, match="no final Amendment V4-1"):
        register_v4.register_amendment_v4_1(root=tmp_path)
    (tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(AMENDMENT_TEXT, encoding="utf-8")
    with pytest.raises(SystemExit, match="protocol_registered_v4"):
        register_v4.register_amendment_v4_1(root=tmp_path)
    assert ledger.read(tmp_path) == []


# ---- Amendment V4-2 recording ---------------------------------------------------------------------------------

AMENDMENT_TEXT_V42 = (AMENDMENT_TEXT + "## Amendment V4-2 (y)\n"
                      "Ledger event protocol_amended (Amendment V4-2): written by the implementer after this text is final.\n")


def _ledger_with_v41(tmp_path):
    from opd.cli import register_v4

    _make_docs(tmp_path)
    (tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(AMENDMENT_TEXT, encoding="utf-8")
    ledger.append("protocol_amended", sha256_of_protocol=H, root=tmp_path)
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    register_v4.register_amendment_v4_1(root=tmp_path)


def test_register_amendment_v4_2_appends_one_event_with_the_new_hash_and_keeps_the_prefix(tmp_path):
    from opd.cli import register_v4

    _ledger_with_v41(tmp_path)
    doc = tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md"
    v41_hash = ledger.file_sha256(doc)
    doc.write_text(AMENDMENT_TEXT_V42, encoding="utf-8")
    before = ledger.ledger_path(tmp_path).read_bytes()
    result = register_v4.register_amendment("V4-2", root=tmp_path)
    after = ledger.ledger_path(tmp_path).read_bytes()
    assert result["amendment"] == "V4-2" and result["prefix_identical"] is True
    assert after.startswith(before.rstrip()[:-1].rstrip())
    assert result["entries_before"] == 3 and result["entries_after"] == 4
    assert result["ledger_sha256_before"] != result["ledger_sha256_after"]
    last = ledger.read(tmp_path)[-1]
    assert last["event"] == "protocol_amended" and "Amendment V4-2" in last["reason"] and "Amendment V4-1" not in last["reason"]
    assert last["sha256_of_protocol"] == ledger.file_sha256(doc) != v41_hash        # the hash of the file as it is now
    assert ledger.read(tmp_path)[:3] == json.loads(before)
    with pytest.raises(SystemExit, match="already in the ledger"):
        register_v4.register_amendment("V4-2", root=tmp_path)
    assert len(ledger.read(tmp_path)) == 4                                           # recorded once only


def test_register_amendment_v4_2_does_not_disturb_the_v4_1_record_and_is_independent_of_it(tmp_path):
    from opd.cli import register_v4

    _ledger_with_v41(tmp_path)
    (tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(AMENDMENT_TEXT_V42, encoding="utf-8")
    register_v4.register_amendment("V4-2", root=tmp_path)
    with pytest.raises(SystemExit, match="Amendment V4-1 is already in the ledger"):
        register_v4.register_amendment("V4-1", root=tmp_path)
    reasons = [e["reason"] for e in ledger.read(tmp_path) if e["event"] == "protocol_amended"]
    assert sum("Amendment V4-1 " in r for r in reasons) == 1 and sum("Amendment V4-2 " in r for r in reasons) == 1


def test_register_amendment_v4_2_refuses_without_final_text_or_registration(tmp_path):
    from opd.cli import register_v4

    _make_docs(tmp_path)
    with pytest.raises(SystemExit, match="no final Amendment V4-2"):
        register_v4.register_amendment("V4-2", root=tmp_path)
    (tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(AMENDMENT_TEXT, encoding="utf-8")   # V4-1 only
    with pytest.raises(SystemExit, match="no final Amendment V4-2"):
        register_v4.register_amendment("V4-2", root=tmp_path)
    (tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(AMENDMENT_TEXT_V42, encoding="utf-8")
    with pytest.raises(SystemExit, match="protocol_registered_v4"):
        register_v4.register_amendment("V4-2", root=tmp_path)
    (tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md").write_text(
        AMENDMENT_TEXT_V42.replace("Ledger event protocol_amended (Amendment V4-2)", "Ledger event x"), encoding="utf-8")
    with pytest.raises(SystemExit, match="no final Amendment V4-2"):
        register_v4.register_amendment("V4-2", root=tmp_path)
    assert ledger.read(tmp_path) == []


def test_the_command_line_accepts_the_v4_2_choice():
    from opd.cli import register_v4

    assert set(register_v4.AMENDMENTS) == {"V4-1", "V4-2"}
    assert register_v4.V4_2_HEADING in (register_v4.project_root() / register_v4.V4_DOC).read_text(encoding="utf-8")
    assert register_v4.V4_2_CLOSING_LINE in (register_v4.project_root() / register_v4.V4_DOC).read_text(encoding="utf-8")
