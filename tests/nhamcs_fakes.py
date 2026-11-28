"""Hand-made NHAMCS-style files for the tests: a dictionary built from config/v4/nhamcs_years.yaml and a few invented
records. No CDC data is used and nothing here resembles a real wait-time distribution."""

from __future__ import annotations

from pathlib import Path

from opd.data import nhamcs

VALUES = {"VMONTH": "3", "VDAYR": "2", "ARRTIME": "0930", "WAITTIME": "15", "IMMEDR": "3", "AGE": "45", "SEX": "1",
          "ARREMS": "2", "INJURY": "0", "HOSPCODE": "101", "REGION": "2", "MSA": "1", "PATWT": "12345.5"}


def mapping(year: int) -> dict:
    return nhamcs.years_config()[year]


def dictionary_text(year: int, shift: dict[str, int] | None = None, drop: tuple[str, ...] = ()) -> str:
    """A Stata dictionary for the year; ``shift`` moves a variable's columns, ``drop`` removes variables."""
    cfg = mapping(year)
    lines = ["infix dictionary {"]
    for name, spec in cfg["variables"].items():
        if name in drop:
            continue
        first, last = spec["first"] + (shift or {}).get(name, 0), spec["last"] + (shift or {}).get(name, 0)
        lines.append(f"  {spec['type']} {name} {first}-{last}" if last > first else f"  {spec['type']} {name} {first}")
    lines += [f"  str LASTCOL {cfg['record_length']}", "}"]
    return "\n".join(lines) + "\n"


def record(year: int, **overrides: str) -> str:
    cfg = mapping(year)
    chars = [" "] * cfg["record_length"]
    for name, spec in cfg["variables"].items():
        width = spec["last"] - spec["first"] + 1
        text = str(overrides.get(name, VALUES[name])).rjust(width)[:width]
        chars[spec["first"] - 1:spec["last"]] = list(text)
    return "".join(chars)


def write_year(base: Path, year: int, records: list[str] | None = None, dictionary: str | None = None) -> Path:
    """Create ``<base>/sealed_<year>`` files where nhamcs.paths(year) expects them."""
    folder = Path(base) / f"sealed_{year}"
    (folder / "raw").mkdir(parents=True)
    (folder / "extracted").mkdir()
    (folder / "raw" / f"eddict{year}.dct").write_text(dictionary or dictionary_text(year), encoding="latin-1")
    labels = "LABEL\n" + "".join(f'{name}="label of {name}"\n' for name in nhamcs.REQUIRED_VARIABLES)
    (folder / "raw" / f"ed{year % 100:02d}lab.txt").write_text(labels, encoding="latin-1")
    rows = records if records is not None else [record(year), record(year, HOSPCODE="102", WAITTIME="-9")]
    (folder / "extracted" / f"ed{year}").write_text("\r\n".join(rows) + "\r\n", encoding="latin-1")
    return folder
