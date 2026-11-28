"""Download and SEAL the external NHAMCS final-test years (2020, 2021, 2022), checking the schema only.

    python -I -m opd.cli.seal_external --years 2020 2021 2022

What it does for each year, into its OWN new empty folder ``<data_dir>/sealed_<year>/`` (outside the repository):
  1. downloads over https from ftp.cdc.gov with curl: the data zip, the Stata dictionary, the SAS labels, the readme and
     the codebook PDF (the PDF is only stored and hashed, never opened: it states outcome totals);
  2. treats everything as untrusted: the zip must be a plain zip with safe member names (no path traversal, no links,
     no absolute paths, bounded size); it is unpacked by copying bytes, never with ``extractall``; nothing is executed;
  3. records the sha256 of every file and makes the files read-only;
  4. checks the SCHEMA only: column names and positions from the dictionary against config/v4/nhamcs_years.yaml, the
     record length and the record count. It never parses, summarises, counts or prints a value of WAITTIME: the data file
     is read as raw bytes to measure line lengths and nothing else;
  5. writes results/nhamcs/seal/seal_report.json and appends one ``external_data_sealed`` ledger event per year.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from opd.config import project_root
from opd.data import nhamcs
from opd.evaluation import ledger

BASE_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS"
MAX_ZIP_BYTES = 100 * 1024 * 1024
MAX_MEMBER_BYTES = 500 * 1024 * 1024
MAX_MEMBERS = 10
REPORT_RELATIVE = Path("results/nhamcs/seal/seal_report.json")


class SealError(RuntimeError):
    """Something about the downloaded material is unsafe or unexpected: nothing is sealed."""


def source_urls(year: int) -> dict[str, str]:
    """Real CDC file names (checked against the directory listings on ftp.cdc.gov)."""
    yy = year % 100
    docs = f"{BASE_URL}/Dataset_Documentation/NHAMCS"
    return {
        "data_zip": f"{BASE_URL}/Datasets/NHAMCS/ed{year}.zip",
        "dictionary": f"{docs}/stata/eddict{year}.dct",
        "labels": f"{docs}/sas/ed{yy:02d}lab.txt",
        "readme": f"{docs}/readme{year}.txt",
        "codebook_pdf": f"{docs}/doc{yy:02d}-ed-508.pdf",
    }


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_member_name(name: str) -> bool:
    """False for absolute paths, drive letters, backslashes, parent references and empty names (zip-slip)."""
    if not name or name.startswith(("/", "\\")) or "\\" in name or ":" in name or "\0" in name:
        return False
    parts = name.split("/")
    return all(part not in ("..", "") for part in parts[:-1]) and parts[-1] not in ("", ".", "..")


def check_zip(path: Path) -> list[zipfile.ZipInfo]:
    """Raise SealError unless the file is a plain, small zip with safe members. Returns the file members."""
    path = Path(path)
    if path.stat().st_size > MAX_ZIP_BYTES:
        raise SealError(f"{path.name}: larger than {MAX_ZIP_BYTES} bytes")
    with path.open("rb") as handle:
        if handle.read(4) != b"PK\x03\x04":
            raise SealError(f"{path.name}: not a plain zip file (bad signature)")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise SealError(f"{path.name}: not a readable zip file ({error})") from error
    with archive:
        members = archive.infolist()
        if len(members) > MAX_MEMBERS:
            raise SealError(f"{path.name}: {len(members)} members (limit {MAX_MEMBERS})")
        files = []
        for info in members:
            if not safe_member_name(info.filename) and not info.filename.endswith("/"):
                raise SealError(f"{path.name}: unsafe member name {info.filename!r} (path traversal)")
            if info.filename.endswith("/"):
                if not safe_member_name(info.filename.rstrip("/") + "/x"):
                    raise SealError(f"{path.name}: unsafe directory name {info.filename!r}")
                continue
            mode = (info.external_attr >> 16) & 0xFFFF
            if mode and stat.S_ISLNK(mode):
                raise SealError(f"{path.name}: member {info.filename!r} is a symbolic link")
            if info.flag_bits & 0x1:
                raise SealError(f"{path.name}: member {info.filename!r} is encrypted")
            if info.file_size > MAX_MEMBER_BYTES:
                raise SealError(f"{path.name}: member {info.filename!r} is larger than {MAX_MEMBER_BYTES} bytes")
            files.append(info)
    return files


def unpack_single(zip_path: Path, destination: Path) -> Path:
    """Copy the one data file out of the zip as plain bytes to ``destination`` (no extractall, no member path used)."""
    files = check_zip(zip_path)
    if len(files) != 1:
        raise SealError(f"{Path(zip_path).name}: expected exactly one data file, found {[i.filename for i in files]}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(zip_path) as archive, archive.open(files[0]) as source, destination.open("xb") as target:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            written += len(chunk)
            if written > MAX_MEMBER_BYTES:
                raise SealError("data file grew past the size limit while unpacking")
            target.write(chunk)
    return destination


def record_shape(data_path: Path) -> dict:
    """Record count and record lengths from raw bytes. Looks at line breaks only; no field is decoded or parsed."""
    data = Path(data_path).read_bytes()
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    lengths: dict[int, int] = {}
    for line in lines:
        size = len(line[:-1] if line.endswith(b"\r") else line)
        lengths[size] = lengths.get(size, 0) + 1
    return {"records": len(lines), "record_lengths": {str(k): v for k, v in sorted(lengths.items())},
            "crlf": b"\r\n" in data[:20_000]}


def check_schema(year: int, spec: list[tuple[str, str, int, int]], label_names: dict[str, str], shape: dict,
                 config: dict) -> dict:
    """Dictionary-level checks. Returns {'ok', 'problems', ...}; the data values are never touched."""
    problems = nhamcs.mapping_problems(spec, config[year]["variables"]) if year in config else [f"no mapping for {year}"]
    dict_length = max((last for *_, last in spec), default=0)
    registered = config.get(year, {}).get("record_length")
    if registered is not None and dict_length != registered:
        problems.append(f"dictionary record length {dict_length} differs from the registered {registered}")
    lengths = [int(k) for k in shape["record_lengths"]]
    if lengths != [dict_length]:
        problems.append(f"data record lengths {sorted(lengths)} do not all equal the dictionary length {dict_length}")
    for name in nhamcs.REQUIRED_VARIABLES:
        if name not in label_names:
            problems.append(f"{name}: no label in the SAS labels file")
    return {"ok": not problems, "problems": problems, "dictionary_columns": len(spec),
            "dictionary_record_length": dict_length,
            "variable_labels": {name: label_names.get(name, "") for name in nhamcs.REQUIRED_VARIABLES}}


def curl_download(url: str, destination: Path) -> None:
    command = ["curl", "--silent", "--show-error", "--location", "--fail", "--proto", "=https", "--proto-redir", "=https",
               "--max-time", "600", "--max-filesize", str(MAX_ZIP_BYTES), "--output", str(destination), url]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SealError(f"download failed for {url}: curl exit {result.returncode} {result.stderr.strip()}")


def prepare_folder(year: int, base: Path) -> Path:
    """A NEW empty folder for the year, never inside the repository."""
    folder = base / f"sealed_{year}"
    repo = project_root().resolve()
    if repo == folder.resolve() or repo in folder.resolve().parents:
        raise SealError(f"{folder} is inside the repository")
    if folder.exists() and any(folder.iterdir()):
        raise SealError(f"{folder} already exists and is not empty: the year is sealed once")
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    (folder / "extracted").mkdir(parents=True, exist_ok=True)
    return folder


def seal_year(year: int, base: Path | None = None, *, download=None, config: dict | None = None) -> dict:
    download = download or curl_download
    base = Path(base) if base else nhamcs.data_dir()
    config = config if config is not None else nhamcs.years_config()
    folder = prepare_folder(year, base)
    urls = source_urls(year)
    dct, lab, data_path = nhamcs.paths(year)
    names = {"data_zip": folder / "raw" / f"ed{year}.zip", "dictionary": dct, "labels": lab,
             "readme": folder / "raw" / f"readme{year}.txt",
             "codebook_pdf": folder / "raw" / f"doc{year % 100:02d}-ed-508.pdf"}
    if folder.resolve() != dct.parents[1].resolve():
        raise SealError("seal folder and nhamcs.paths() disagree; refusing to continue")
    for key, url in urls.items():
        download(url, names[key])
    unpack_single(names["data_zip"], data_path)
    shape = record_shape(data_path)
    spec = nhamcs.parse_dictionary(dct.read_text(encoding="latin-1"))
    label_names = nhamcs.labels(year)
    mapping = check_schema(year, spec, label_names, shape, config)
    files = {}
    for key, path in {**names, "data_file": data_path}.items():
        files[key] = {"file": path.relative_to(folder).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_of(path),
                      "source_url": urls.get(key, "unpacked from data_zip")}
        os.chmod(path, stat.S_IREAD)
    return {"year": year, "folder": f"sealed_{year}", "files": files, "records": shape["records"],
            "record_lengths": shape["record_lengths"], "crlf": shape["crlf"], "mapping_check": mapping}


def canonical_sha256(block: dict) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def write_report(blocks: dict[int, dict], root: Path | None = None) -> Path:
    root = Path(root) if root else project_root()
    path = root / REPORT_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"years": {}}
    existing["years"].update({str(y): b for y, b in blocks.items()})
    existing.update({"waittime_summarised": False, "schema_check_only": True,
                     "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "note": "Only column positions, record counts and record lengths were read. No WAITTIME value, "
                             "count or statistic was computed or copied from the data or the codebook."})
    path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None, root: Path | None = None, download=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022])
    parser.add_argument("--base", type=Path, default=None, help="folder that receives sealed_<year> (default: data_nhamcs)")
    args = parser.parse_args(argv)
    if nhamcs.BASE_YEAR in args.years:
        parser.error("2019 is development data and is not sealed here")
    blocks = {}
    for year in args.years:
        blocks[year] = seal_year(year, args.base, download=download)
        print(f"{year}: {blocks[year]['records']} records, lengths {blocks[year]['record_lengths']}, "
              f"mapping ok={blocks[year]['mapping_check']['ok']}")
    report = write_report(blocks, root)
    for year, block in blocks.items():
        status = "mapping ok" if block["mapping_check"]["ok"] else "MAPPING MISMATCH: " + "; ".join(block["mapping_check"]["problems"])
        ledger.append("external_data_sealed", sha256_of_protocol=canonical_sha256(block), months_read=[],
                      reason=f"NHAMCS {year} sealed, schema check only ({status}); sha256_of_protocol is the hash of this "
                             f"year's block in results/nhamcs/seal/seal_report.json",
                      details={"year": year, "dataset": f"nhamcs{year}", "data_zip_sha256": block["files"]["data_zip"]["sha256"],
                               "data_file_sha256": block["files"]["data_file"]["sha256"],
                               "dictionary_sha256": block["files"]["dictionary"]["sha256"], "records": block["records"],
                               "mapping_ok": block["mapping_check"]["ok"], "waittime_summarised": False}, root=root)
    print(f"report: {report}")
    return 0 if all(b["mapping_check"]["ok"] for b in blocks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
