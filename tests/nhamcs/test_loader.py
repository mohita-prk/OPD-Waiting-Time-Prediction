"""The NHAMCS loader (shared by the three NHAMCS tasks). Skipped when the CDC files are not on this machine."""

import numpy as np
import pytest

from opd.data import nhamcs

pytestmark = pytest.mark.skipif(not nhamcs.available(), reason="NHAMCS 2019 files not found (see src/opd/data/nhamcs.py)")


def test_the_layout_covers_the_whole_record_and_matches_the_published_counts():
    spec = nhamcs.layout()
    assert len(spec) == 911 and max(last for *_, last in spec) == 2380           # CDC dictionary, record length 2,380
    raw = nhamcs.load_raw()
    assert raw.shape == (19_481, 911)
    assert (raw["WAITTIME"] >= 0).sum() == 16_369                                 # also what a public GitHub project reports
    assert (raw["WAITTIME"] == -9).sum() == 2_648 and (raw["WAITTIME"] == -7).sum() == 464


def test_visits_have_only_arrival_time_information_and_a_valid_wait():
    visits = nhamcs.load_visits()
    assert len(visits) == 16_369 and (visits[nhamcs.TARGET] >= 0).all()
    assert visits["hospital"].nunique() == 195 and visits["record_id"].is_unique
    leaky = {"LOV", "LOS", "ADMITHOS", "HDDIAG1", "NUMMED", "TOTDIAG", "TOTPROC", "BOARDED", "DIAG1"}
    assert not leaky & set(visits.columns)
    assert visits["arrival_hour"].between(0, 23).all()
    assert visits["triage"].dropna().isin([0, 1, 2, 3, 4, 5, 7]).all()


def test_the_target_is_the_skewed_distribution_the_codebook_describes():
    stats = nhamcs.describe_target(nhamcs.load_visits())
    assert stats["median"] == 15 and abs(stats["mean"] - 39.2) < 0.1 and stats["max"] == 1440
    assert stats["skew"] > 5 and stats["p99"] > 300


def test_unknown_codes_become_missing_when_keeping_unseen_patients():
    all_rows = nhamcs.load_visits(valid_wait_only=False)
    assert len(all_rows) == 19_481 and all_rows[nhamcs.TARGET].isna().sum() == 2_648 + 464
    assert not np.isin(all_rows["age"].dropna(), nhamcs.UNKNOWN_CODES).any()
