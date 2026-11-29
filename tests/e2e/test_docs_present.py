"""The responsible-AI documents exist, say the data is synthetic, and the model card's numbers are sourced.

The model card ends with a table 'Where each number comes from' (number | file | JSON path). Two checks:
1. every row of that table is true: the number, rounded as written, equals the value at that path in the file;
2. every decimal number written in the card before the table appears in the table, so no number is unsourced.
Version numbers such as 3.0.0 are not treated as measurements. Integers (counts, years) are not checked.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODEL_CARD = ROOT / "docs" / "MODEL_CARD.md"
DATASHEET = ROOT / "docs" / "DATASHEET.md"
RISK_REGISTER = ROOT / "docs" / "RISK_REGISTER.md"
SECURITY = ROOT / "SECURITY.md"

TABLE_HEADING = "## Where each number comes from"
VERSION = re.compile(r"\b\d+\.\d+\.\d+\b")
DECIMAL = re.compile(r"\d+\.\d+")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def split_card(text: str) -> tuple[str, str]:
    """The card before the table, and the table section."""
    head, marker, table = text.partition(TABLE_HEADING)
    assert marker, f"{TABLE_HEADING!r} is missing from the model card"
    return head, table


def table_rows(table_text: str) -> list[tuple[str, str, str]]:
    """(number as written, file, json path) for each data row of the markdown table."""
    rows = []
    for line in table_text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        if len(cells) != 3:
            continue
        number, file, path = cells
        if number.lower().startswith("number as written") or set(number) <= set("-: "):
            continue                                  # header and separator rows
        rows.append((number, file, path))
    return rows


def value_at(data, path: str):
    """Follow 'a/b/0/c' through dicts and lists."""
    node = data
    for key in path.split("/"):
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def matches(written: str, value) -> bool:
    """Does the number as written equal the file's value, rounded the way it was written?"""
    text = written.strip()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if text.endswith("%"):                            # a fraction in the file, a percentage in the card
        stated = float(text[:-1]) / 100
        return round(stated, 3) == round(float(value), 3)
    if "." not in text:
        return float(text.replace(",", "")) == float(value)
    decimals = len(text.split(".")[1])
    return math.isclose(round(float(value), decimals), float(text), abs_tol=1e-9)


def normalised(written: str) -> str:
    return written.strip().lstrip("+-").rstrip("%")


# ------------------------------------------------------------------------------------------------ the tests
@pytest.mark.parametrize("path", [MODEL_CARD, DATASHEET, RISK_REGISTER, SECURITY], ids=lambda p: p.name)
def test_document_exists_and_is_not_empty(path):
    assert path.is_file(), f"{path} is missing"
    assert len(read(path).strip()) > 500


@pytest.mark.parametrize("path", [MODEL_CARD, DATASHEET, RISK_REGISTER], ids=lambda p: p.name)
def test_document_says_the_data_is_synthetic(path):
    assert "Synthetic data" in read(path)


def test_the_number_table_exists_and_is_not_trivial():
    _, table = split_card(read(MODEL_CARD))
    assert len(table_rows(table)) >= 50


def test_every_row_of_the_number_table_matches_its_json_file():
    _, table = split_card(read(MODEL_CARD))
    wrong = []
    for written, file, path in table_rows(table):
        source = (ROOT / file).resolve()
        assert source.is_file() and source.suffix == ".json", f"{file}: not a JSON file in the repository"
        assert ROOT in source.parents, f"{file}: outside the repository"
        try:
            value = value_at(json.loads(read(source)), path)
        except (KeyError, IndexError, ValueError, TypeError):
            wrong.append(f"{written}: path {path} not found in {file}")
            continue
        if not matches(written, value):
            wrong.append(f"{written}: {file} {path} holds {value!r}")
    assert not wrong, "numbers that do not match their source:\n" + "\n".join(wrong)


def test_every_decimal_in_the_model_card_is_in_the_number_table():
    head, table = split_card(read(MODEL_CARD))
    listed = {normalised(number) for number, _, _ in table_rows(table)}
    written = set(DECIMAL.findall(VERSION.sub("", head)))
    unsourced = sorted(written - listed)
    assert not unsourced, f"decimals in the card missing from 'Where each number comes from': {unsourced}"
