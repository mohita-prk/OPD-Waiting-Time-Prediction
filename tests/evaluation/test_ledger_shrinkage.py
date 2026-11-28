"""Ledger event ``shrinkage_r_frozen`` (S4): only after protocol_registered_v4, needs its details, frozen once, append-only.
Temporary ledgers only; the project's own ledger is never touched."""

import json

import pytest

from opd.evaluation import ledger

H = "a" * 64
GOOD = {"r": 0.59, "source_file_sha256": "b" * 64, "development_data_statement": "development data only (NHAMCS 2019)"}


def registered(tmp_path):
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)


def test_the_event_is_known_and_needs_the_v4_protocol_first(tmp_path):
    assert "shrinkage_r_frozen" in ledger.EVENTS and "shrinkage_r_frozen" in ledger.V4_EVENTS
    with pytest.raises(ValueError, match="protocol_registered_v4"):
        ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details=GOOD, root=tmp_path)
    assert ledger.read(tmp_path) == []
    registered(tmp_path)
    entry = ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details=GOOD, root=tmp_path)
    assert entry["event"] == "shrinkage_r_frozen" and entry["details"] == GOOD
    assert [e["event"] for e in ledger.read(tmp_path)] == ["protocol_registered_v4", "shrinkage_r_frozen"]


@pytest.mark.parametrize("missing", ["r", "source_file_sha256", "development_data_statement"])
def test_each_detail_field_is_required(tmp_path, missing):
    registered(tmp_path)
    details = {k: v for k, v in GOOD.items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details=details, root=tmp_path)
    with pytest.raises(ValueError, match=missing):
        ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details={**GOOD, missing: ""}, root=tmp_path)
    with pytest.raises(ValueError):
        ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, root=tmp_path)           # no details at all
    assert len(ledger.read(tmp_path)) == 1


@pytest.mark.parametrize("bad_r", [-0.1, float("nan"), float("inf"), True, "0.5", None])
def test_r_must_be_a_finite_number_not_below_zero(tmp_path, bad_r):
    registered(tmp_path)
    with pytest.raises(ValueError):
        ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details={**GOOD, "r": bad_r}, root=tmp_path)
    ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details={**GOOD, "r": 0.0}, root=tmp_path)   # r = 0 is a valid estimate


@pytest.mark.parametrize("digest", ["short", "B" * 64, "g" * 64, 12345])
def test_the_source_file_hash_must_be_a_sha256(tmp_path, digest):
    registered(tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details={**GOOD, "source_file_sha256": digest}, root=tmp_path)


def test_r_is_frozen_once_and_needs_a_protocol_hash(tmp_path):
    registered(tmp_path)
    with pytest.raises(ValueError, match="sha256_of_protocol"):
        ledger.append("shrinkage_r_frozen", sha256_of_protocol="", details=GOOD, root=tmp_path)
    ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details=GOOD, root=tmp_path)
    with pytest.raises(ValueError, match="already in the ledger"):
        ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details={**GOOD, "r": 0.7}, root=tmp_path)
    assert len(ledger.read(tmp_path)) == 2


def test_old_entries_stay_a_byte_identical_prefix_after_the_event(tmp_path):
    ledger.append("protocol_registered", sha256_of_protocol=H, root=tmp_path)
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=tmp_path)
    before = ledger.ledger_path(tmp_path).read_bytes()
    ledger.append("shrinkage_r_frozen", sha256_of_protocol=H, details=GOOD, root=tmp_path)
    after = ledger.ledger_path(tmp_path).read_bytes()
    assert after.startswith(before[: before.rindex(b"]")].rstrip())
    assert json.loads(after)[:2] == json.loads(before)
    assert len(json.loads(after)) == 3
