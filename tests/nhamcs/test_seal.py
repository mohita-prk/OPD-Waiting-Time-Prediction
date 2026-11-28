"""Sealing the external NHAMCS years: unsafe zips are rejected, schema is checked, WAITTIME is never summarised.
Hand-made files only; the real sealed files are used only for hash checks when present."""

import json
import zipfile
from pathlib import Path

import pytest
from nhamcs_fakes import dictionary_text, record

from opd.cli import seal_external as seal
from opd.data import nhamcs
from opd.evaluation import ledger


def make_zip(path: Path, members: dict[str, bytes], link: str | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
        if link:
            info = zipfile.ZipInfo(link)
            info.external_attr = (0o120777 << 16)
            archive.writestr(info, "target")
    return path


def test_member_name_rules():
    assert seal.safe_member_name("ed2020") and seal.safe_member_name("dir/ed2020")
    for bad in ("../evil", "a/../../evil", "/abs", "\\abs", "C:/x", "a\\b", "", "dir/", "x\0y"):
        assert not seal.safe_member_name(bad), bad


def test_zip_slip_is_rejected(tmp_path):
    path = make_zip(tmp_path / "bad.zip", {"../evil.txt": b"x", "ed2020": b"y"})
    with pytest.raises(seal.SealError, match="path traversal"):
        seal.check_zip(path)
    with pytest.raises(seal.SealError, match="path traversal"):
        seal.unpack_single(path, tmp_path / "out" / "ed2020")
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "out" / "ed2020").exists()


def test_absolute_member_symlink_and_not_a_zip_are_rejected(tmp_path):
    with pytest.raises(seal.SealError, match="unsafe"):
        seal.check_zip(make_zip(tmp_path / "abs.zip", {"/etc/passwd": b"x"}))
    with pytest.raises(seal.SealError, match="symbolic link"):
        seal.check_zip(make_zip(tmp_path / "link.zip", {"ed2020": b"y"}, link="shortcut"))
    fake = tmp_path / "fake.zip"
    fake.write_bytes(b"MZ\x90\x00 this is an executable, not a zip")
    with pytest.raises(seal.SealError, match="not a plain zip"):
        seal.check_zip(fake)
    with pytest.raises(seal.SealError, match="exactly one data file"):
        seal.unpack_single(make_zip(tmp_path / "two.zip", {"a": b"1", "b": b"2"}), tmp_path / "o")


def test_a_plain_zip_unpacks_by_copying_bytes(tmp_path):
    zip_path = make_zip(tmp_path / "ok.zip", {"ed2020": b"hello\r\n"})
    out = seal.unpack_single(zip_path, tmp_path / "x" / "ed2020")
    assert out.read_bytes() == b"hello\r\n"
    with pytest.raises(FileExistsError):                       # never overwrites
        seal.unpack_single(zip_path, out)


def test_record_shape_counts_lines_only(tmp_path):
    data = tmp_path / "d"
    data.write_bytes(b"abc\r\nabc\r\nabcd\r\n")
    shape = seal.record_shape(data)
    assert shape["records"] == 3 and shape["record_lengths"] == {"3": 2, "4": 1} and shape["crlf"]
    data.write_bytes(b"ab\ncd")
    assert seal.record_shape(data)["records"] == 2


def test_schema_check_reports_mismatches():
    config = nhamcs.years_config()
    spec = nhamcs.parse_dictionary(dictionary_text(2022))
    labels = {name: "x" for name in nhamcs.REQUIRED_VARIABLES}
    shape = {"records": 2, "record_lengths": {"2382": 2}}
    assert seal.check_schema(2022, spec, labels, shape, config)["ok"]
    bad = seal.check_schema(2021, spec, labels, shape, config)
    assert not bad["ok"] and any("HOSPCODE" in p for p in bad["problems"])
    short = seal.check_schema(2022, spec, labels, {"records": 2, "record_lengths": {"2382": 1, "2000": 1}}, config)
    assert any("record lengths" in p for p in short["problems"])
    no_label = seal.check_schema(2022, spec, {}, shape, config)
    assert any("no label" in p for p in no_label["problems"])


def fake_download(year, bad_dictionary=False):
    """A stand-in for curl: writes hand-made files where the real ones would go."""
    urls = seal.source_urls(year)
    rows = ("\r\n".join([record(year), record(year, HOSPCODE="9")]) + "\r\n").encode("latin-1")
    labels = "LABEL\n" + "".join(f'{n}="label {n}"\n' for n in nhamcs.REQUIRED_VARIABLES)
    dictionary = dictionary_text(year, shift={"HOSPCODE": 2} if bad_dictionary else None)

    def download(url, destination):
        destination = Path(destination)
        if url == urls["data_zip"]:
            make_zip(destination, {f"ed{year}": rows})
        elif url == urls["dictionary"]:
            destination.write_text(dictionary, encoding="latin-1")
        elif url == urls["labels"]:
            destination.write_text(labels, encoding="latin-1")
        else:
            destination.write_bytes(b"documentation " + url.encode())
    return download


def test_source_urls_use_the_real_cdc_names():
    urls = seal.source_urls(2021)
    assert urls["data_zip"].endswith("/Datasets/NHAMCS/ed2021.zip") and urls["dictionary"].endswith("/stata/eddict2021.dct")
    assert urls["labels"].endswith("/sas/ed21lab.txt") and urls["codebook_pdf"].endswith("doc21-ed-508.pdf")
    assert all(u.startswith("https://ftp.cdc.gov/") for u in urls.values())


def test_seal_main_writes_report_hashes_and_ledger_in_temp_places(tmp_path, monkeypatch):
    base, root = tmp_path / "data", tmp_path / "repo"
    base.mkdir()
    monkeypatch.setenv("OPD_NHAMCS_DIR", str(base))
    code = seal.main(["--years", "2020", "2022", "--base", str(base)], root=root, download=fake_download_all())
    assert code == 0
    report = json.loads((root / seal.REPORT_RELATIVE).read_text(encoding="utf-8"))
    assert report["waittime_summarised"] is False and set(report["years"]) == {"2020", "2022"}
    block = report["years"]["2022"]
    assert block["records"] == 2 and block["record_lengths"] == {"2382": 2} and block["mapping_check"]["ok"]
    assert all(len(f["sha256"]) == 64 for f in block["files"].values()) and set(block["files"]) >= {"data_zip", "data_file"}
    text = json.dumps(report).lower()
    assert "mean" not in text and "median" not in text and "missing" not in text      # no statistics of any column
    events = ledger.read(root)
    assert [e["event"] for e in events] == ["external_data_sealed"] * 2
    assert events[1]["details"]["year"] == 2022 and events[1]["details"]["waittime_summarised"] is False
    assert events[1]["sha256_of_protocol"] == seal.canonical_sha256(block)
    assert (base / "sealed_2020" / "extracted" / "ed2020").is_file()
    with pytest.raises(seal.SealError, match="sealed once"):                            # a second run into the same folder
        seal.seal_year(2020, base, download=fake_download(2020))


def fake_download_all():
    downloads = {y: fake_download(y) for y in (2020, 2021, 2022)}

    def download(url, destination):
        year = next(y for y in downloads if url in seal.source_urls(y).values())
        return downloads[year](url, destination)
    return download


def test_a_mapping_mismatch_is_recorded_and_makes_the_exit_code_nonzero(tmp_path, monkeypatch):
    base, root = tmp_path / "data", tmp_path / "repo"
    base.mkdir()
    monkeypatch.setenv("OPD_NHAMCS_DIR", str(base))
    code = seal.main(["--years", "2021", "--base", str(base)], root=root, download=fake_download(2021, bad_dictionary=True))
    assert code == 1
    report = json.loads((root / seal.REPORT_RELATIVE).read_text(encoding="utf-8"))
    assert not report["years"]["2021"]["mapping_check"]["ok"]
    assert "MAPPING MISMATCH" in ledger.read(root)[0]["reason"]


def test_2019_cannot_be_sealed_and_the_folder_must_be_outside_the_repo(tmp_path):
    with pytest.raises(SystemExit):
        seal.main(["--years", "2019"], root=tmp_path)
    from opd.config import project_root
    with pytest.raises(seal.SealError, match="inside the repository"):
        seal.prepare_folder(2020, project_root() / "tmp_not_created")


def test_the_sealing_module_never_decodes_data_columns():
    source = Path(seal.__file__).read_text(encoding="utf-8")
    for forbidden in ("read_fwf", "load_raw", "load_visits", "read_csv", "describe_target", ".extractall(", ".extract("):
        assert forbidden not in source, forbidden


def test_real_seal_report_has_no_wait_statistics_when_present():
    from opd.config import project_root
    path = project_root() / seal.REPORT_RELATIVE
    if not path.exists():
        pytest.skip("seal report not generated on this machine")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["waittime_summarised"] is False
    for block in report["years"].values():
        assert set(block) == {"year", "folder", "files", "records", "record_lengths", "crlf", "mapping_check"}
