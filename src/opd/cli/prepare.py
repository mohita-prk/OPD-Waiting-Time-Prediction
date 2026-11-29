"""Pipeline stage ``prepare``: one data contract for training data and serving data.

Both the labelled data and the September holdout go through the same cleaning rules (units, placeholder
values, stuck sensors, duplicates) and are then validated, including the repeated-value rule. Suspicious
waits are written to ``quarantine.csv`` for review instead of being changed or dropped.

Labelled inputs are the earlier cleaned train/later files (the raw files are not in the repo, see the
project README), so values the old pipeline imputed cannot be told apart from real readings, except
where they form a long identical run, which the stuck-run rule catches.

    python -m opd.cli.prepare                      # V3 profile (default): outputs in paths.work_dir, unchanged
    OPD_PROFILE=v4 python -m opd.cli.prepare       # V4 profile: flag instead of fix; outputs in <work_dir>_v4

In the V4 profile no value is rescaled: a target outside 0-1440 minutes or a distance above 100 km is removed from the
cleaned data and written to ``quarantine.csv`` with its ORIGINAL value and a ``reason_code``; every value set to missing
(sentinel, stuck run) is listed with its reason code in ``value_changes.csv``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from opd.config import is_v4, load_config, project_root
from opd.data.cleaning import clean
from opd.data.schema import RAW_FEATURES
from opd.data.validation import DataValidationError, assert_valid, validate_frame


def frame_sha256(frame: pd.DataFrame) -> str:
    # Explicit line endings: pandas would otherwise use the operating system's (CRLF on Windows, LF on Linux), so the
    # same data gave different hashes on the two. CRLF keeps every hash registered so far (they were made on Windows).
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\r\n").encode("utf-8")).hexdigest()


def sort_by_date(frame: pd.DataFrame) -> pd.DataFrame:
    """Stable (date, record_id) order: the stuck-run rule depends on row order."""
    key = pd.to_datetime(frame["date"])
    return (frame.assign(_date=key).sort_values(["_date", "record_id"], kind="stable")
            .drop(columns="_date").reset_index(drop=True))


def quarantine_rows(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows to review, kept in the data: waits above the typo threshold that no rule changed."""
    column, threshold = cfg["cleaning"]["target_column"], cfg["cleaning"]["target_typo_threshold"]
    flagged = frame[frame[column] > threshold]
    return pd.DataFrame({"record_id": flagged["record_id"], "date": flagged["date"],
                         column: flagged[column], "reason": "wait_above_typo_threshold"}
                        ).reset_index(drop=True)


QUARANTINE_V4_COLUMNS = ["source", "record_id", "date", "flagged_column", "original_value", "reason_code"]


def quarantine_rows_v4(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """V4 quarantine file: one row per flagged value with the original value and a reason code.

    ``parts`` maps a source name ("labelled", "holdout") to the ``CleaningReport.quarantine`` frame of that source.
    """
    rows = []
    for source, frame in parts.items():
        if frame.empty:
            continue
        value = frame.apply(lambda r: r[r["flagged_column"]], axis=1)
        rows.append(pd.DataFrame({"source": source, "record_id": frame["record_id"].to_numpy(),
                                  "date": frame["date"].to_numpy(), "flagged_column": frame["flagged_column"].to_numpy(),
                                  "original_value": value.to_numpy(), "reason_code": frame["reason_code"].to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=QUARANTINE_V4_COLUMNS)


def _v4_check_before_cleaning(frame: pd.DataFrame, labelled: bool, wait_range: tuple[float, float]) -> None:
    """V4 structural check before cleaning. Out-of-range targets and distances are NOT errors here: the flaggers
    quarantine them with a reason code. Everything else (types, categories, missing, duplicate ids) still stops the run."""
    flagged_here = {("distance_km", "out_of_range"), ("wait_min", "out_of_range")}
    issues = [i for i in validate_frame(frame, labelled=labelled, unique_ids=True, wait_range=wait_range)
              if (i.column, i.rule) not in flagged_here]
    if issues:
        raise DataValidationError(issues)


def prepare(root: Path | None = None) -> dict:
    root = root or project_root()
    cfg = load_config(root)
    if is_v4(cfg):
        return prepare_v4(root, cfg)
    paths = cfg["paths"]
    work_dir = root / paths["work_dir"]
    work_dir.mkdir(parents=True, exist_ok=True)

    parts = []
    for name in paths["labelled_files"]:
        part = pd.read_csv(root / paths["processed_dir"] / name)
        part["source"] = "train" if name.startswith("train") else "later"
        parts.append(part)
    labelled = sort_by_date(pd.concat(parts, ignore_index=True))
    stuck_rule = (tuple(cfg["cleaning"]["stuck_columns"]), int(cfg["cleaning"]["stuck_min_run"]))
    assert_valid(labelled, labelled=True, unique_ids=True)           # structure and ranges, before cleaning
    keep = ["record_id", "date", *RAW_FEATURES, cfg["cleaning"]["target_column"], "source"]
    labelled = labelled[keep]
    # Same rules as serving, except the target-typo rule: the old pipeline already repaired its typos and
    # the waits above the threshold that remain are plausible surge waits (quarantined below, not changed).
    labelled, labelled_report = clean(labelled, cfg, labelled=False, batch=True)
    assert_valid(labelled, labelled=True, unique_ids=True, stuck=stuck_rule)
    quarantine = quarantine_rows(labelled, cfg)

    holdout_raw = sort_by_date(pd.read_csv(root / paths["holdout_raw"]))
    holdout, holdout_report = clean(holdout_raw, cfg, labelled=False, batch=True)
    assert_valid(holdout, labelled=False, unique_ids=True, stuck=stuck_rule)

    labelled.to_csv(work_dir / "labelled.csv", index=False)
    holdout.to_csv(work_dir / "holdout_clean.csv", index=False)
    quarantine.to_csv(work_dir / "quarantine.csv", index=False)

    report = {
        "labelled_rows": int(len(labelled)),
        "labelled_by_source": labelled["source"].value_counts().to_dict(),
        "date_range": [labelled["date"].min(), labelled["date"].max()],
        "labelled_cleaning": labelled_report.as_dict(),
        "quarantine_rows": int(len(quarantine)),
        "labelled_sha256": frame_sha256(labelled),
        "holdout_rows": int(len(holdout)),
        "holdout_cleaning": holdout_report.as_dict(),
        "holdout_sha256": frame_sha256(holdout),
        "note": "Raw train/later CSVs are not available; labelled data is the earlier cleaned version "
                "(missing values were median-imputed by the old pipeline). Long identical runs left by that "
                "imputation are marked missing by the stuck-run rule; isolated imputed values cannot be found.",
    }
    (work_dir / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def prepare_v4(root: Path, cfg: dict) -> dict:
    """The V4 profile of ``prepare``: flag and quarantine instead of fix. Writes to ``<work_dir>_v4`` so the V3
    outputs (part of the frozen tree) are never overwritten."""
    paths = cfg["paths"]
    work_dir = root / paths.get("work_dir_v4", f"{paths['work_dir']}_v4")
    work_dir.mkdir(parents=True, exist_ok=True)
    wait_range = (float(cfg["ranges"]["wait_min"][0]), float(cfg["ranges"]["wait_min"][1]))

    parts = []
    for name in paths["labelled_files"]:
        part = pd.read_csv(root / paths["processed_dir"] / name)
        part["source"] = "train" if name.startswith("train") else "later"
        parts.append(part)
    labelled = sort_by_date(pd.concat(parts, ignore_index=True))
    stuck_rule = (tuple(cfg["cleaning"]["stuck_columns"]), int(cfg["cleaning"]["stuck_min_run"]))
    _v4_check_before_cleaning(labelled, True, wait_range)
    keep = ["record_id", "date", *RAW_FEATURES, cfg["cleaning"]["target_column"], "source"]
    labelled = labelled[keep]
    labelled, labelled_report = clean(labelled, cfg, labelled=True, batch=True)
    assert_valid(labelled, labelled=True, unique_ids=True, stuck=stuck_rule, wait_range=wait_range)

    holdout_raw = sort_by_date(pd.read_csv(root / paths["holdout_raw"]))
    holdout, holdout_report = clean(holdout_raw, cfg, labelled=False, batch=True)
    assert_valid(holdout, labelled=False, unique_ids=True, stuck=stuck_rule)

    quarantine = quarantine_rows_v4({"labelled": labelled_report.quarantine, "holdout": holdout_report.quarantine})
    tagged = [report.changes.assign(source=name) for name, report in
              (("labelled", labelled_report), ("holdout", holdout_report)) if len(report.changes)]
    changes = pd.concat(tagged, ignore_index=True) if tagged else labelled_report.changes.assign(source=[])
    labelled.to_csv(work_dir / "labelled.csv", index=False)
    holdout.to_csv(work_dir / "holdout_clean.csv", index=False)
    quarantine.to_csv(work_dir / cfg["cleaning"].get("quarantine_file", "quarantine.csv"), index=False)
    changes.to_csv(work_dir / "value_changes.csv", index=False)

    report = {
        "profile": "v4",
        "labelled_rows": int(len(labelled)),
        "labelled_cleaning": labelled_report.as_dict(),
        "holdout_rows": int(len(holdout)),
        "holdout_cleaning": holdout_report.as_dict(),
        "quarantine_rows": int(len(quarantine)),
        "quarantine_by_reason": quarantine["reason_code"].value_counts().to_dict(),
        "value_changes": int(len(changes)),
        "labelled_sha256": frame_sha256(labelled),
        "holdout_sha256": frame_sha256(holdout),
    }
    (work_dir / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(prepare(), indent=2))


if __name__ == "__main__":
    main()
