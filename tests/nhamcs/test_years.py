"""Per-year NHAMCS loading: mapping check, hospital keys, and the final-data guard. Uses hand-made files only."""

import pytest
from nhamcs_fakes import dictionary_text, record, write_year

from opd.data import nhamcs
from opd.evaluation import ledger

H = "d" * 64


@pytest.fixture
def sealed_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_NHAMCS_DIR", str(tmp_path))
    nhamcs._load_raw_cached.cache_clear()
    yield tmp_path
    nhamcs._load_raw_cached.cache_clear()


@pytest.fixture
def ledger_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("ledger")
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=root)
    return root


def test_paths_keep_2019_and_give_every_other_year_its_own_folder(sealed_dir):
    dct, lab, data = nhamcs.paths()
    assert (dct.name, lab.name, data.name) == ("eddict2019.dct", "ed19lab.txt", "ed2019")
    assert dct.parent == sealed_dir / "raw" and nhamcs.paths(2019) == nhamcs.paths()
    dct, lab, data = nhamcs.paths(2021)
    assert dct == sealed_dir / "sealed_2021" / "raw" / "eddict2021.dct"
    assert lab.name == "ed21lab.txt" and data == sealed_dir / "sealed_2021" / "extracted" / "ed2021"


def test_config_has_the_three_external_years_and_2022_is_shifted():
    cfg = nhamcs.years_config()
    assert set(cfg) >= {2019, 2020, 2021, 2022}
    for year in cfg:
        assert set(cfg[year]["variables"]) == set(nhamcs.REQUIRED_VARIABLES)
        assert cfg[year]["variables"]["ARRTIME"]["type"] == "str" and cfg[year]["variables"]["WAITTIME"]["first"] == 8
    assert cfg[2021]["variables"]["HOSPCODE"]["first"] == 542 and cfg[2022]["variables"]["HOSPCODE"]["first"] == 544


def test_a_matching_dictionary_passes_and_each_kind_of_mismatch_is_named():
    for year in (2020, 2022):
        nhamcs.verify_mapping(year, spec=nhamcs.parse_dictionary(dictionary_text(year)))
    spec = nhamcs.parse_dictionary(dictionary_text(2020, shift={"HOSPCODE": 2}))
    with pytest.raises(nhamcs.MappingError, match="HOSPCODE.*544-546.*542-544"):
        nhamcs.verify_mapping(2020, spec=spec)
    spec = nhamcs.parse_dictionary(dictionary_text(2020, drop=("IMMEDR",)))
    with pytest.raises(nhamcs.MappingError, match="IMMEDR: missing from the dictionary"):
        nhamcs.verify_mapping(2020, spec=spec)
    text = dictionary_text(2020).replace("  str ARRTIME", "  int ARRTIME")
    with pytest.raises(nhamcs.MappingError, match="ARRTIME: dictionary type"):
        nhamcs.verify_mapping(2020, spec=nhamcs.parse_dictionary(text))
    text = dictionary_text(2020).replace("LASTCOL 2382", "LASTCOL 2400")
    with pytest.raises(nhamcs.MappingError, match="record length 2400"):
        nhamcs.verify_mapping(2020, spec=nhamcs.parse_dictionary(text))
    with pytest.raises(nhamcs.MappingError, match="no mapping"):
        nhamcs.verify_mapping(2030, spec=[])


def test_2022_layout_is_not_accepted_as_2021():
    spec_2022 = nhamcs.parse_dictionary(dictionary_text(2022))
    with pytest.raises(nhamcs.MappingError):
        nhamcs.verify_mapping(2021, spec=spec_2022)


def test_other_years_are_refused_without_stage_final_or_without_the_logged_protocol(sealed_dir, tmp_path_factory):
    write_year(sealed_dir, 2020)
    empty = tmp_path_factory.mktemp("empty_ledger")
    for stage in ("development", "final"):
        with pytest.raises(ledger.FinalAccessError):
            nhamcs.load_visits(year=2020, stage=stage, ledger_root=empty)
        with pytest.raises(ledger.FinalAccessError):
            nhamcs.load_raw(2020, stage=stage, ledger_root=empty)
    ledger.append("protocol_registered_v4", sha256_of_protocol=H, root=empty)
    with pytest.raises(ledger.FinalAccessError, match="stage"):
        nhamcs.load_visits(year=2020, ledger_root=empty)


def test_a_mapping_mismatch_stops_the_run_before_any_data_is_read(sealed_dir, ledger_dir, monkeypatch):
    write_year(sealed_dir, 2021, dictionary=dictionary_text(2021, shift={"WAITTIME": 1}))

    def forbidden(*args, **kwargs):
        raise AssertionError("the data file was read before the mapping was verified")
    monkeypatch.setattr(nhamcs.pd, "read_fwf", forbidden)
    with pytest.raises(nhamcs.MappingError, match="WAITTIME"):
        nhamcs.load_visits(year=2021, stage="final", ledger_root=ledger_dir)


def test_hospital_key_carries_the_year_and_2019_style_columns_stay(sealed_dir, ledger_dir):
    write_year(sealed_dir, 2022, records=[record(2022, HOSPCODE="7", WAITTIME="10"), record(2022, HOSPCODE="9", WAITTIME="20"),
                                          record(2022, HOSPCODE="7", WAITTIME="-7")])
    visits = nhamcs.load_visits(year=2022, stage="final", ledger_root=ledger_dir)
    assert list(visits["hospital_key"]) == ["2022:7", "2022:9"] and list(visits["hospital"]) == ["2022:7", "2022:9"]
    assert list(visits["triage"]) == [3, 3] and list(visits["month"]) == [3, 3] and visits["arrival_hour"].iloc[0] == 9
    everyone = nhamcs.load_visits(valid_wait_only=False, year=2022, stage="final", ledger_root=ledger_dir)
    assert len(everyone) == 3


def test_missing_files_give_a_clear_error_after_the_guards(sealed_dir, ledger_dir):
    with pytest.raises(FileNotFoundError):                    # no sealed folder: the dictionary cannot be read
        nhamcs.load_raw(2020, stage="final", ledger_root=ledger_dir)


@pytest.mark.skipif(not nhamcs.available(), reason="NHAMCS 2019 files not found")
def test_2019_is_unchanged_and_matches_the_config():
    nhamcs.verify_mapping(2019)
    visits = nhamcs.load_visits()
    assert visits["hospital"].dtype.name == "Int64" and (visits["hospital_key"] == "2019:" + visits["hospital"].astype(str)).all()
    assert len(visits) == 16_369


@pytest.mark.parametrize("year", [2020, 2021, 2022])
def test_sealed_dictionaries_match_the_mapping_when_present(year):
    if not (nhamcs.paths(year)[0].is_file()):
        pytest.skip(f"sealed NHAMCS {year} dictionary not on this machine")
    nhamcs.verify_mapping(year)                                # dictionary only, no data value is read
