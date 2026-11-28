"""The evaluation ledger is append-only and its hashes are stable (Mohita)."""

import json

import pytest

from opd.evaluation import ledger


def test_append_keeps_earlier_entries_unchanged(tmp_path):
    first = ledger.append("protocol_registered", sha256_of_protocol="a" * 64, root=tmp_path)
    ledger.append("selection_frozen", sha256_of_protocol="a" * 64, sha256_frozen_tree="b" * 64,
                  months_read=[4, 5, 6, 7], root=tmp_path)
    entries = ledger.read(tmp_path)
    assert [e["event"] for e in entries] == ["protocol_registered", "selection_frozen"]
    assert entries[0] == first
    assert entries[1]["months_read"] == [4, 5, 6, 7]


def test_unknown_event_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        ledger.append("peeked_at_august", sha256_of_protocol="a" * 64, root=tmp_path)
    assert ledger.read(tmp_path) == []


def test_tree_hash_is_stable_and_sensitive_to_content_and_name(tmp_path):
    (tmp_path / "config").mkdir()
    target = tmp_path / "config" / "x.yaml"
    target.write_text("a: 1\n", encoding="utf-8")
    first = ledger.tree_sha256(tmp_path)
    assert first == ledger.tree_sha256(tmp_path)
    target.write_text("a: 2\n", encoding="utf-8")
    assert ledger.tree_sha256(tmp_path) != first
    target.write_text("a: 1\n", encoding="utf-8")
    target.rename(tmp_path / "config" / "y.yaml")
    assert ledger.tree_sha256(tmp_path) != first


def test_file_hash_matches_known_value(tmp_path):
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc")
    assert ledger.file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    json.dumps(ledger.read(tmp_path))
