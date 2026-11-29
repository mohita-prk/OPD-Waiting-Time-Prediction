"""The V4 section of results/README.md is generated from the V4 JSON files and says only what they say.

deploy/build_results_readme.py builds the section from results/v4/final/*.json, results/v4/dev/dev_results.json and
results/v4/shrinkage_r.json. These tests check that the section exists, that every table is labelled REAL or SYNTHETIC,
that the numbers in the tables are the numbers in the JSON (each checked with its own formatting, not the generator's
code), that the pre-registered decision sentence is there, that the committed README is a fresh render, and that the
generator fails loudly (no placeholder) when a JSON key or file is missing.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
README = REPO / "results" / "README.md"
V4 = REPO / "results" / "v4"
HEADING = "## V4 evaluation (NHAMCS real data and synth_v2 synthetic)"
DECISION = "B0, no candidate adopted; unchanged by final results"
REAL_YEARS = ("nhamcs2022", "nhamcs2021", "nhamcs2020")
FINALS = (*REAL_YEARS, "synth_v2")
PLACEHOLDERS = ("TODO", "TBD", "N/A", "nan", "None", "null", "??", "placeholder")


def builder():
    spec = importlib.util.spec_from_file_location("build_results_readme_v4", REPO / "deploy" / "build_results_readme.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def j(name: str) -> dict:
    return json.loads((V4 / name).read_text(encoding="utf-8"))


def section_text() -> str:
    text = README.read_text(encoding="utf-8")
    assert HEADING in text, "the V4 section is missing from results/README.md"
    body = text.split(HEADING, 1)[1]
    return HEADING + body.split("\n## ", 1)[0]


def dataset_block(name: str) -> str:
    """The text of one dataset's ### subsection."""
    titles = {"nhamcs2022": "### NHAMCS 2022, PRIMARY", "nhamcs2021": "### NHAMCS 2021, SECONDARY",
              "nhamcs2020": "### NHAMCS 2020, STRESS TEST", "synth_v2": "### synth_v2 months 11-12",
              "nonregression": "### Non-regression on the old synthetic set"}
    text = section_text()
    start = text.index(titles[name])
    ends = [text.find("\n### ", start + 5)]
    return text[start:ends[0] if ends[0] != -1 else len(text)]


def tables(block: str) -> list[tuple[str, list[list[str]]]]:
    """(the line above the table, rows as lists of cells including the header) for each markdown table in block."""
    lines, out, i = block.splitlines(), [], 0
    while i < len(lines):
        if lines[i].startswith("|") and (i == 0 or not lines[i - 1].startswith("|")):
            above = next(x for x in reversed(lines[:i]) if x.strip())
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split(" | ")])
                i += 1
            out.append((above, rows))
        else:
            i += 1
    return out


def data_rows(rows: list[list[str]]) -> list[list[str]]:
    return rows[2:]                                                   # drop the header and the |---| separator


def num_ci(cell: str) -> tuple[float, float, float]:
    m = re.match(r"\s*([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]", cell)
    assert m, f"no 'x [lo, hi]' in {cell!r}"
    return float(m[1]), float(m[2]), float(m[3])


def close(written: float, value: float, decimals: int) -> bool:
    return abs(written - round(value, decimals)) < 10 ** -(decimals + 3)


# ------------------------------------------------------------------------------------------------ section, labels, links
def test_the_v4_section_exists_with_its_headline_decision():
    text = section_text()
    assert text.startswith(HEADING)
    assert DECISION in text
    for name in (*FINALS, "nonregression"):                           # the sentence is derived from every file's block
        h = j(f"final/{name}.json")["headline_decision"]
        assert (h["candidate"], h["outcome"], h["changed_by_final_results"]) == ("B0", "no candidate adopted", False)
    dev = j("dev/dev_results.json")["decision"]
    assert all(x["chosen"] == "B0" and x["outcome"] == "no candidate adopted" for x in dev.values())


def test_every_table_is_labelled_real_or_synthetic_and_the_label_matches_the_file():
    expected = {"nhamcs2022": "REAL", "nhamcs2021": "REAL", "nhamcs2020": "REAL", "synth_v2": "SYNTHETIC", "nonregression": "SYNTHETIC"}
    counted = 0
    for name, kind in expected.items():
        assert j(f"final/{name}.json")["kind"] == kind
        found = tables(dataset_block(name))
        assert len(found) == (4 if name in REAL_YEARS else 2 if name == "synth_v2" else 1), name
        for above, rows in found:
            assert f"**{kind}.**" in above, f"{name}: table not introduced by its {kind} label: {above[:80]!r}"
            assert f"({kind})" in rows[0][0], f"{name}: header {rows[0][0]!r} has no {kind} label"
            counted += 1
    assert counted == 4 * 3 + 2 + 1
    assert "**REAL**" in section_text() and "**SYNTHETIC**" in section_text()


def test_the_real_tables_say_they_are_not_an_indian_outpatient_clinic():
    for name in REAL_YEARS:
        assert "not an Indian outpatient clinic" in dataset_block(name)
    assert "not evidence about any real clinic" in dataset_block("synth_v2")


def test_links_point_at_the_summary_and_the_per_dataset_markdown_and_they_exist():
    text = section_text()
    assert "(../docs/V4_FINAL_RESULTS.md)" in text
    for name in (*FINALS, "nonregression"):
        assert f"(v4/final/{name}.md)" in text
        assert (V4 / "final" / f"{name}.md").is_file()
    assert (REPO / "docs" / "V4_FINAL_RESULTS.md").is_file()


def test_the_section_prints_no_placeholder():
    text = section_text()
    for token in PLACEHOLDERS:
        assert not re.search(rf"(?<![A-Za-z]){re.escape(token)}(?![A-Za-z])", text), f"placeholder {token!r} in the V4 section"


# ------------------------------------------------------------------------------------------------ numbers equal the JSON
@pytest.mark.parametrize("name", FINALS)
def test_candidate_table_numbers_equal_the_json(name):
    d = j(f"final/{name}.json")
    found = tables(dataset_block(name))
    rows = data_rows(found[0][1])
    assert len(rows) == len(d["table"])
    for row, (key, t) in zip(rows, d["table"].items(), strict=True):
        assert row[0] == t["name"]
        mean, lo, hi = num_ci(row[1])
        assert (close(mean, t["mae_minutes"]["mean"], 2), close(lo, t["mae_minutes"]["ci_low"], 2), close(hi, t["mae_minutes"]["ci_high"], 2)) == (True,) * 3
        if t["vs_B0"] is None:
            assert row[2] == "reference"
        else:
            delta, dlo, dhi = num_ci(row[2])
            assert close(delta, t["vs_B0"]["delta"], 2) and close(dlo, t["vs_B0"]["ci_low"], 2) and close(dhi, t["vs_B0"]["ci_high"], 2)
            assert t["vs_B0"]["verdict"] in row[2]
        if key == "PHYSICS":
            assert row[3] == "no interval" and row[6] == "not applicable"
            continue
        cov, clo, chi = num_ci(row[3])
        m = t["marginal"]
        assert close(cov, m["coverage"], 3) and close(clo, m["ci_low"], 3) and close(chi, m["ci_high"], 3)
        assert row[3].endswith("in band" if m["in_band"] else "OUT of band")
        w = t["worst_group"]
        assert row[4].startswith(f"{w['coverage']:.3f} (") and f"n = {w['n']})" in row[4]
        assert row[5] == f"{t['units']['share_below_floor']:.1%}"
        assert row[6] == t["criteria_7_4"]["verdict"] and row[6].startswith(("MET", "NOT MET"))


@pytest.mark.parametrize("name", FINALS)
def test_long_wait_coverage_equals_the_json(name):
    d = j(f"final/{name}.json")
    rows = data_rows(tables(dataset_block(name))[1][1])
    expected = [(t["name"], next(b for b in d["metrics"][k]["by_true_wait_band"] if b["slice"] == "> 200")) for k, t in d["table"].items() if k != "PHYSICS"]
    assert len(rows) == len(expected)
    for row, (label, band) in zip(rows, expected, strict=True):
        assert row[0] == label and row[1].startswith(str(band["n"])) and row[2] == f"{band['coverage']:.3f}"
    if name == "synth_v2":
        assert all("insufficient evidence" in r[1] for r in rows)       # 3 visits above 200 minutes


@pytest.mark.parametrize("name", REAL_YEARS)
def test_offset_replay_and_exceedance_equal_the_json(name):
    d = j(f"final/{name}.json")
    found = tables(dataset_block(name))
    for row, (key, e) in zip(data_rows(found[2][1]), d["secondary_offset_replay"]["table"].items(), strict=True):
        p, mo = e["paired_with_vs_without"], e["mae_with_offsets"]
        assert row[0] == d["table"][key]["name"] and row[1] == f"{e['mae_without_offsets']['mean']:.2f}"
        mean, lo, hi = num_ci(row[2])
        assert close(mean, mo["mean"], 2) and close(lo, mo["ci_low"], 2) and close(hi, mo["ci_high"], 2)
        delta, dlo, dhi = num_ci(row[3])
        assert close(delta, p["delta"], 3) and close(dlo, p["ci_low"], 3) and close(dhi, p["ci_high"], 3) and p["verdict"] in row[3]
    for row, e in zip(data_rows(found[3][1]), d["exceedance"]["thresholds"].values(), strict=True):
        assert row[0] == f"over {e['threshold_minutes']:.0f} min" and row[1] == str(e["n_positive"]) and row[2] == f"{e['base_rate']:.3f}"
        auc, alo, ahi = num_ci(row[3])
        assert close(auc, e["auc_clamped"]["value"], 3) and close(alo, e["auc_clamped"]["ci_low"], 3) and close(ahi, e["auc_clamped"]["ci_high"], 3)
        s, slo, shi = num_ci(row[4])
        sk = e["brier_skill_clamped"]
        assert close(s, sk["value"], 3) and close(slo, sk["ci_low"], 3) and close(shi, sk["ci_high"], 3)


def test_nonregression_numbers_equal_the_json():
    nr = j("final/nonregression.json")
    rows = data_rows(tables(dataset_block("nonregression"))[0][1])
    assert len(rows) == len(nr["comparison_with_v3_record"]) == 4
    for row, c in zip(rows, nr["comparison_with_v3_record"].values(), strict=True):
        a, b = c["v4"], c["v3_recorded"]
        assert row[1].startswith(f"{a['mae']:.2f} / {b['mae']:.2f}")
        assert row[2].startswith(f"{a['coverage']:.3f} / {b['coverage']:.3f}")
        assert row[3] == f"{a['underestimation_rate']:.3f} / {b['underestimation_rate']:.3f}"
    assert "no improvement is claimed" in dataset_block("nonregression")


def test_a_known_headline_number_is_the_json_value():
    """One number checked by hand from the primary file, independently of the formatting code."""
    d = j("final/nhamcs2022.json")
    row = data_rows(tables(dataset_block("nhamcs2022"))[0][1])[0]
    assert d["table"]["B0"]["mae_minutes"]["mean"] == pytest.approx(float(row[1].split()[0]), abs=0.005)
    assert d["frozen_r"]["r"] == j("shrinkage_r.json")["r"]
    assert f"frozen r = {d['frozen_r']['r']:.4f}" in dataset_block("nhamcs2022")


# ------------------------------------------------------------------------------------------------ fresh render, loud failure
def test_the_committed_v4_section_is_a_fresh_render():
    fresh = "\n".join(builder().v4_section(V4)).rstrip("\n")
    assert section_text().rstrip("\n") == fresh, "the V4 section is stale or edited by hand: run python deploy/build_results_readme.py"


def copy_v4(dest: Path) -> Path:
    for rel in ("final/nhamcs2022.json", "final/nhamcs2021.json", "final/nhamcs2020.json", "final/synth_v2.json",
                "final/nonregression.json", "dev/dev_results.json", "shrinkage_r.json"):
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(V4 / rel, dest / rel)
    return dest


def drop(path: Path, *keys: str) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    node = data
    for key in keys[:-1]:
        node = node[key]
    del node[keys[-1]]
    path.write_text(json.dumps(data), encoding="utf-8")


def test_a_copy_of_the_json_renders_the_same_section(tmp_path):
    copy_v4(tmp_path)
    assert builder().v4_section(tmp_path) == builder().v4_section(V4)


@pytest.mark.parametrize("rel, keys", [
    ("final/nhamcs2022.json", ("table", "C1", "marginal", "coverage")),
    ("final/nhamcs2022.json", ("table", "B0", "criteria_7_4", "verdict")),
    ("final/nhamcs2022.json", ("secondary_offset_replay", "table", "B0", "paired_with_vs_without")),
    ("final/nhamcs2021.json", ("exceedance", "thresholds", "gt_120", "brier_skill_clamped")),
    ("final/nhamcs2020.json", ("metrics", "C3", "by_true_wait_band")),
    ("final/nhamcs2022.json", ("metrics", "B0", "units", "floor")),
    ("final/synth_v2.json", ("table", "C3", "worst_group")),
    ("final/synth_v2.json", ("headline_decision", "outcome")),
    ("final/nonregression.json", ("comparison_with_v3_record", "C1_vs_V3_champion", "v4")),
    ("dev/dev_results.json", ("decision", "nhamcs", "outcome")),
    ("shrinkage_r.json", ("year",)),
])
def test_the_generator_fails_loudly_when_a_json_key_is_missing(tmp_path, rel, keys):
    copy_v4(tmp_path)
    drop(tmp_path / rel, *keys)
    with pytest.raises(KeyError):
        builder().v4_section(tmp_path)


def test_the_generator_fails_loudly_when_a_file_is_missing(tmp_path):
    copy_v4(tmp_path)
    (tmp_path / "final" / "synth_v2.json").unlink()
    with pytest.raises(FileNotFoundError):
        builder().v4_section(tmp_path)


def test_the_generator_refuses_a_changed_decision(tmp_path):
    copy_v4(tmp_path)
    path = tmp_path / "final" / "nhamcs2021.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["headline_decision"]["changed_by_final_results"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        builder().v4_section(tmp_path)
