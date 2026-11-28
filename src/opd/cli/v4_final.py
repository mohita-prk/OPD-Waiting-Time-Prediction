"""V4 FINAL stage: each final data set is read ONCE (docs/EVALUATION_PROTOCOL_V4.md section 9 and Amendment V4-2).

    python -I -m opd.cli.v4_final --dataset nhamcs2022      # primary (REAL, US emergency departments)
    python -I -m opd.cli.v4_final --dataset nhamcs2021      # secondary (REAL)
    python -I -m opd.cli.v4_final --dataset nhamcs2020      # COVID-year stress test (REAL), reported separately, never pooled
    python -I -m opd.cli.v4_final --dataset synth_v2        # synth_v2 months 11-12 (SYNTHETIC)
    python -I -m opd.cli.v4_final --dataset nonregression   # old registered synthetic set (seed 20261127), non-regression only
    python -I -m opd.cli.v4_final --dataset all             # the four final data sets in protocol order, then the non-regression run
    python -I -m opd.cli.v4_final --dataset nhamcs2022 --rerun-reason "why"      # a rerun, logged
    python -I -m opd.cli.v4_final --dataset nhamcs2022 --dry-run                 # DRY RUN on development data (see below)

Dry run (``--dry-run``). Exercises the same code path on DEVELOPMENT data only: NHAMCS 2019 (stage development) is the stand-in
test year for 2022/2021/2020 (the sealed folders are never opened; ``sealed_guard`` raises on any other year), synth_v2 uses the
development windows m = 9 and 10 (never months 11-12), the non-regression run skips its ledger event. It writes only
``results/v4/final_dryrun/<dataset>.json/.md``, appends NO ledger event, neither checks nor creates the exit-3 markers and skips the
order guard. The exit-2 guards (tree hash, protocol hash, dev_results hash) still apply. Every output is labelled "DRY RUN:
development data used as a stand-in; not a final result; leakage possible (the model was fitted on the same hospitals)".

Headline decision. Amendment V4-2 (i): the single final read reports ALL candidates descriptively (B0, the queue-physics
formula on synth_v2, C1 as it is, C1 with the shared layer, C2, C3, C4) with the same endpoints, subgroup tables and verdicts
versus B0 as protocol sections 5 and 6 define them. The pre-registered headline decision (B0, "no candidate adopted") is NOT
changed by these results; nothing can be adopted from the final data. No decision rule is applied here.

Exit codes
    0  ran (result files written, ledger event appended)
    2  refused: no V4 ``selection_frozen`` entry; the frozen tree hash changed; the protocol file differs from the LATEST
       ``protocol_amended`` / ``protocol_registered_v4`` hash in the ledger (or Amendment V4-2 is not recorded); the frozen
       dev_results.json (or the frozen r file) differs from the hash recorded at selection; a data set was requested out of
       the protocol order (2022, 2021, 2020, synth_v2)
    3  refused: ``results/v4/final/<dataset>.json`` already exists or the ledger already has the run, and no --rerun-reason
    4  NHAMCS dictionary does not match ``config/v4/nhamcs_years.yaml`` (MappingError): stops BEFORE WAITTIME is read; no result file
    5  a data file is not on this machine
    6  an internal check failed (the frame is not the requested year, a final month is missing, the ledger refused the event)

Design. NHAMCS 2020/2021/2022: every candidate is fitted on ALL 195 NHAMCS 2019 hospitals with the SAME functions as
``v4_dev`` (shared layer = Mondrian log CQR by triage with hospital-grouped cross-conformal scores from an inner 5-fold
GroupKFold, seed 20261128, min_group_n 100; frozen r from results/v4/shrinkage_r.json, never re-estimated); the whole year is
the test set. synth_v2: windows m = 11 and 12 (train months < m-1, calibrate month m-1, test month m). The old synthetic set:
C1 as it is and C1 with the shared layer on its months 11-12, compared factually with the recorded V3 result.
Every result file is written (JSON first, then the markdown rendered from that JSON) BEFORE the ledger event is appended.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from opd.calibration.mondrian import clinic_group
from opd.cli import nhamcs_native as nn
from opd.cli import v4_calibration_check as cc
from opd.cli import v4_dev as dev
from opd.cli import v4_exceedance_check as ex
from opd.cli import v4_offset_replay as voff
from opd.config import project_root
from opd.data import nhamcs
from opd.evaluation import ledger
from opd.evaluation.backtest import run_backtest

TARGET = nhamcs.TARGET
OUT_DIR = "results/v4/final"
DRYRUN_DIR = "results/v4/final_dryrun"
DRY_RUN_TEXT = ("DRY RUN: development data used as a stand-in; not a final result; leakage possible (the model was fitted on the "
                "same hospitals)")
PROTOCOL_REL = dev.PROTOCOL_REL
DEV_RESULTS_REL = "results/v4/dev/dev_results.json"
V3_SYNTHETIC_FINAL_REL = "results/evaluation/final_test_synthetic.json"
SELECTION_PREFIX = "V4 development selection"
ORDER = ("nhamcs2022", "nhamcs2021", "nhamcs2020", "synth_v2")          # protocol 9.1
NONREG = "nonregression"
CHOICES = (*ORDER, NONREG, "all")
YEARS = {"nhamcs2022": 2022, "nhamcs2021": 2021, "nhamcs2020": 2020}
NONREG_DATASET = "old_synthetic_seed_20261127"
FINAL_MONTHS = (11, 12)
ROLES = {
    "nhamcs2022": "PRIMARY final result (external temporal test)",
    "nhamcs2021": "SECONDARY final result",
    "nhamcs2020": "COVID-year STRESS TEST, reported separately and never pooled with 2021-2022",
    "synth_v2": "SYNTHETIC final result (months 11-12; our schema, with queue features)",
    NONREG: "NON-REGRESSION check only (old synthetic set); never a selection, never a claim of improvement",
}
HEADLINE_SENTENCE = ("The pre-registered headline decision (B0, 'no candidate adopted') is NOT changed by these final results "
                     "(Amendment V4-2 (i)). Nothing can be adopted from the final data; adopting any candidate needs a new "
                     "pre-registered development-and-final cycle on new data.")
HEADLINE = {"candidate": "B0", "adopted": False, "outcome": "no candidate adopted", "changed_by_final_results": False,
            "statement": HEADLINE_SENTENCE, "source": "docs/EVALUATION_PROTOCOL_V4.md Amendment V4-2 (i); ledger event selection_frozen"}
LIMITS = tuple(dev.LIMITS[:-1]) + (
    "These are FINAL-stage results, reported descriptively for every candidate (Amendment V4-2 (i)). They do not select, tune or "
    "adopt anything; the data were read once; after this stage nothing is revisited, retuned or reselected (protocol 9.4).",)
LABELS = {
    "REAL": "NHAMCS REAL (US emergency departments, CDC NHAMCS {year}, FINAL data read once; not an Indian outpatient clinic, "
            "not any specific hospital)",
    "synth_v2": "synth_v2 SYNTHETIC (generated by this project's own code, months 11-12, FINAL data read once; not evidence about "
                "any real clinic)",
    NONREG: "SYNTHETIC (old registered synthetic set, generator seed 20261127, months 11-12, NON-REGRESSION only; its months were "
            "already read in V3; not evidence about any real clinic)",
}


class Refused(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------------------------------------------------- hashes
def source_sha256() -> dict[str, str]:
    """sha256 of the five source files the final stage imported (recorded in every result file and ledger event)."""
    files = {"v4_dev.py": dev, "v4_calibration_check.py": cc, "v4_offset_replay.py": voff, "v4_exceedance_check.py": ex}
    out = {f"src/opd/cli/{name}": ledger.file_sha256(Path(module.__file__)) for name, module in files.items()}
    out["src/opd/cli/v4_final.py"] = ledger.file_sha256(Path(__file__))
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------------------ guards
def v4_selection(entries: list[dict]) -> dict:
    chosen = [e for e in entries if e.get("event") == "selection_frozen" and str(e.get("reason", "")).startswith(SELECTION_PREFIX)]
    if not chosen:
        raise Refused(2, "refused: the ledger has no V4 selection_frozen entry (run opd.cli.v4_dev --stage freeze first)")
    return chosen[-1]


def selection_facts(entry: dict) -> dict:
    try:
        return json.loads(str(entry["reason"]).split(": ", 1)[1])
    except (IndexError, ValueError):
        raise Refused(2, "refused: the V4 selection_frozen entry does not carry readable facts") from None


def latest_protocol_entry(entries: list[dict]) -> dict:
    """The LATEST ``protocol_amended`` / ``protocol_registered_v4`` entry from the V4 registration on."""
    starts = [i for i, e in enumerate(entries) if e.get("event") == "protocol_registered_v4"]
    if not starts:
        raise Refused(2, "refused: the ledger has no protocol_registered_v4 entry")
    tail = [e for e in entries[starts[0]:] if e.get("event") in ("protocol_amended", "protocol_registered_v4")]
    return tail[-1]


def check_frozen(root: Path) -> dict:
    """Refuse (exit 2) unless everything frozen at selection is unchanged. Opens no data file."""
    entries = ledger.read(root)
    selection = v4_selection(entries)
    facts = selection_facts(selection)
    tree = ledger.tree_sha256(root)
    if tree != selection.get("sha256_frozen_tree"):
        raise Refused(2, "refused: the frozen code/config/data tree differs from the hash recorded at selection_frozen "
                         f"({tree} now, {selection.get('sha256_frozen_tree')} then)")
    protocol_path = root / PROTOCOL_REL
    if not protocol_path.is_file():
        raise Refused(2, f"refused: {PROTOCOL_REL} is missing")
    protocol = ledger.file_sha256(protocol_path)
    latest = latest_protocol_entry(entries)
    if protocol != latest.get("sha256_of_protocol"):
        raise Refused(2, f"refused: {PROTOCOL_REL} (sha256 {protocol}) differs from the latest {latest['event']} hash in the ledger "
                         f"({latest.get('sha256_of_protocol')})")
    start = next(i for i, e in enumerate(entries) if e.get("event") == "protocol_registered_v4")
    if not any(e.get("event") == "protocol_amended" and "Amendment V4-2" in str(e.get("reason", "")) for e in entries[start:]):
        raise Refused(2, "refused: Amendment V4-2 is not recorded in the ledger (python -I -m opd.cli.register_v4 --amendment V4-2)")
    results = root / DEV_RESULTS_REL
    if not results.is_file():
        raise Refused(2, f"refused: the development result {DEV_RESULTS_REL} is missing")
    recorded = facts.get("dev_results_sha256")
    if ledger.file_sha256(results) != recorded:
        raise Refused(2, f"refused: {DEV_RESULTS_REL} differs from the hash recorded at selection_frozen ({recorded})")
    return {"selection": selection, "facts": facts, "frozen_tree_sha256": tree, "protocol_sha256": protocol,
            "protocol_ledger_entry": {"event": latest["event"], "time_utc": latest["time_utc"]}, "dev_results_sha256": recorded}


def expand(dataset: str) -> list[str]:
    return [*ORDER, NONREG] if dataset == "all" else [dataset]


def check_order(requested: list[str], entries: list[dict]) -> None:
    """A final data set may be read only when every earlier one of the protocol order is in the ledger (or read just before)."""
    done = {(e.get("details") or {}).get("dataset") for e in entries if e.get("event") == "v4_final_run"}
    for name in requested:
        if name in ORDER:
            missing = [d for d in ORDER[:ORDER.index(name)] if d not in done]
            if missing:
                raise Refused(2, f"refused: {name} was requested out of the protocol order {list(ORDER)}; "
                                 f"read {missing} first (protocol 9.1)")
            done.add(name)


def result_paths(root: Path, name: str, out_dir: str = OUT_DIR) -> tuple[Path, Path]:
    return root / out_dir / f"{name}.json", root / out_dir / f"{name}.md"


def ledger_runs(entries: list[dict], name: str) -> list[dict]:
    if name == NONREG:
        return [e for e in entries if e.get("event") == "non_regression_run" and (e.get("details") or {}).get("dataset") == NONREG_DATASET]
    return [e for e in entries if e.get("event") == "v4_final_run" and (e.get("details") or {}).get("dataset") == name]


def check_not_run(requested: list[str], root: Path, rerun_reason: str) -> None:
    entries = ledger.read(root)
    for name in requested:
        path = result_paths(root, name)[0]
        if (path.exists() or ledger_runs(entries, name)) and not rerun_reason:
            raise Refused(3, f"refused: {name} was already read (result file {'exists' if path.exists() else 'missing'}, "
                             f"ledger runs {len(ledger_runs(entries, name))}); pass --rerun-reason \"<why>\" to run again (it is logged)")


# ------------------------------------------------------------------------------------------------------------ settings
def load_settings(root: Path | None = None) -> dict:
    root = root or project_root()
    settings = dev.load_settings(root)
    settings["exceedance"] = ex.load_settings(root)
    return settings


class Backend:
    """Where the data come from. Tests replace it with tiny invented frames; the real run reads the files."""

    def check_mapping(self, year: int) -> None:
        nhamcs.verify_mapping(year)                         # dictionary only; MappingError before any data value is read

    def nhamcs_development(self) -> pd.DataFrame:
        return nhamcs.load_visits(year=nhamcs.BASE_YEAR, stage="development")

    def nhamcs_year(self, year: int, root: Path) -> pd.DataFrame:
        return nhamcs.load_visits(year=year, stage="final", ledger_root=root)

    def synth_final(self, root: Path) -> tuple[pd.DataFrame, dict]:
        from opd.evaluation.datasets import load_dataset

        ledger.require_final_access("synth_v2 months 11-12", "final", root)
        return load_dataset("synthetic_v2", root, stage="final", ledger_root=root)

    def old_synthetic(self, root: Path) -> tuple[pd.DataFrame, dict]:
        from opd.evaluation.datasets import load_dataset

        return load_dataset("synthetic", root)


@contextlib.contextmanager
def sealed_guard():
    """Dry run only: any access to an NHAMCS year other than 2019, or to a stage other than development, raises. The guard sits on
    ``nhamcs.paths`` (every dictionary, label and data file path goes through it) and on ``nhamcs.load_visits``."""
    original_paths, original_load = nhamcs.paths, nhamcs.load_visits

    def guarded_paths(year: int = nhamcs.BASE_YEAR):
        if int(year) != nhamcs.BASE_YEAR:
            raise PermissionError(f"dry run: NHAMCS {year} is sealed final-test data and is never opened in a dry run")
        return original_paths(year)

    def guarded_load(*args, **kwargs):
        year = kwargs.get("year", args[1] if len(args) > 1 else nhamcs.BASE_YEAR)
        stage = kwargs.get("stage", "development")
        if int(year) != nhamcs.BASE_YEAR or stage != "development":
            raise PermissionError(f"dry run: load_visits(year={year}, stage={stage!r}) is refused; only NHAMCS 2019 in development")
        return original_load(*args, **kwargs)

    nhamcs.paths, nhamcs.load_visits = guarded_paths, guarded_load
    try:
        yield
    finally:
        nhamcs.paths, nhamcs.load_visits = original_paths, original_load


class DryRunBackend(Backend):
    """Development data only. Every requested NHAMCS year is replaced by NHAMCS 2019 (stage development, hospital key 2019:HOSPCODE);
    the sealed folders are never opened. synth_v2 is read through the development stage (months 1-10 only)."""

    def check_mapping(self, year: int) -> None:
        nhamcs.verify_mapping(nhamcs.BASE_YEAR)

    def nhamcs_year(self, year: int, root: Path) -> pd.DataFrame:
        return nhamcs.load_visits(year=nhamcs.BASE_YEAR, stage="development")

    def synth_final(self, root: Path) -> tuple[pd.DataFrame, dict]:
        from opd.evaluation.datasets import load_dataset

        frame, cfg = load_dataset("synthetic_v2", root, stage="development")
        if set(pd.to_datetime(frame["date"]).dt.month) & set(FINAL_MONTHS):
            raise Refused(6, "refused: a dry run never reads synth_v2 months 11-12")
        return frame, cfg


# ------------------------------------------------------------------------------------------------------------- NHAMCS
def prepare_year_frame(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    """The year's visits with the numeric hospital code ``v4_dev`` uses as group id (the key ``year:HOSPCODE`` is kept).

    A hospital key from another year is refused: codes are reassigned every year and never compared across years."""
    keys = frame["hospital_key"].astype(str)
    if not keys.str.startswith(f"{year}:").all():
        raise Refused(6, f"refused: the frame is not NHAMCS {year} only (hospital keys must all start with '{year}:')")
    out = frame.reset_index(drop=True).copy()
    out["hospital_key"] = keys.reset_index(drop=True)
    out["hospital"] = out["hospital_key"].str.split(":").str[1].astype("int64")
    return out


class DevelopmentFit:
    """Every candidate fitted on ALL NHAMCS 2019 hospitals, once, with the functions of ``v4_dev``.

    For one candidate kind the inner hospital-grouped K-fold over all 195 hospitals gives the out-of-fold raw quantiles (the
    calibration scores' inputs), and the model for the test year is refit on all of them. This is ``v4_dev.cross_conformal_raw``
    with the fits kept, so the same 2019 fits serve every test year."""

    def __init__(self, train: pd.DataFrame, settings: dict):
        self.train = train.reset_index(drop=True)
        self.settings = settings
        self.fit_fns = dev.nhamcs_fit_fns(settings)
        self.kinds = tuple(self.fit_fns)
        self._fitted: dict[str, tuple[np.ndarray, object]] = {}

    def raw(self, kind: str, test: pd.DataFrame) -> dict:
        if kind not in self._fitted:
            design, train = self.settings["design"], self.train
            hospitals = train["hospital"].astype("int64").to_numpy()
            oof = np.full((len(train), 3), np.nan)
            for fit_idx, held_idx in cc.inner_grouped_folds(hospitals, design["inner_n_splits"], design["inner_seed"]):
                oof[held_idx] = self.fit_fns[kind](train.iloc[fit_idx])(train.iloc[held_idx])
            if np.isnan(oof).any():
                raise RuntimeError("an inner fold left a training row without an out-of-fold prediction")
            self._fitted[kind] = (oof, self.fit_fns[kind](train))
        oof, full = self._fitted[kind]
        return {"cal": oof, "cal_y": self.train[TARGET].to_numpy(float), "cal_group": cc.triage_keys(self.train),
                "test": full(test), "n_cal_hospitals": int(self.train["hospital"].nunique()), "n_cal_rows": int(len(self.train))}

    def as_it_is(self, test: pd.DataFrame) -> dict:
        """C1 as it is: 25% hospital hold-out of the 2019 hospitals, additive CQR."""
        return cc.fit_raw_fold(self.train, test, self.settings)


def evaluate_nhamcs_year(fit: DevelopmentFit, test: pd.DataFrame, settings: dict, r: float, year: int) -> dict:
    """All candidates on one whole year (REAL). The year is the test set; nothing is fitted on it."""
    rows = test.reset_index(drop=True)
    y = rows[TARGET].to_numpy(float)
    groups = cc.triage_keys(rows)
    ev = settings["evaluation"]
    arrays: dict[str, dict] = {}
    replays: dict[str, list] = {}
    for kind in fit.kinds:
        ccraw = fit.raw(kind, rows)
        cal = cc.calibrate_arrays(ccraw, groups, settings)
        arrays[kind] = {"lo": cal["mondrian_log_cqr"][0], "hi": cal["mondrian_log_cqr"][1], "med": ccraw["test"][:, 1]}
        replays[kind] = [voff.replay_fold(ccraw, rows, r, settings, np.random.default_rng(ev["seed"]))]
        print(f"{year}: {kind} done", file=sys.stderr, flush=True)
    asis = fit.as_it_is(rows)
    cal = cc.calibrate_arrays(asis, groups, settings)
    arrays["C1_asis"] = {"lo": cal["additive_cqr"][0], "hi": cal["additive_cqr"][1], "med": asis["test"][:, 1]}
    boot = nn.ClusterBootstrap(rows["hospital"].astype("int64").to_numpy(), ev["bootstrap"]["resamples"], ev["bootstrap"]["seed"])
    detail = dev.assemble_nhamcs(rows, y, arrays, replays, boot, settings, [], r)
    exceedance = evaluate_exceedance(fit.train, rows, settings)
    label = LABELS["REAL"].format(year=year)
    out_of_range = settings["wait_range"]
    return {
        "dataset": f"nhamcs{year}", "kind": "REAL", "label": label, "year": year,
        "data": {"n_rows": int(len(rows)), "n_hospitals": int(rows["hospital_key"].nunique()), "year": year,
                 "hospital_key": "year:HOSPCODE (codes are reassigned each year; the numeric code is used only inside this year)",
                 "triage_counts": {k: int(v) for k, v in pd.Series(groups).value_counts().sort_index().items()},
                 "wait_range_check": {"allowed": out_of_range,
                                      "n_outside": int(np.sum((y < out_of_range[0]) | (y > out_of_range[1])))},
                 "fit_on": f"ALL {int(fit.train['hospital'].nunique())} NHAMCS 2019 hospitals ({len(fit.train)} visits)",
                 "queue_features": False, "test_set": f"The whole of NHAMCS {year} is the test set (no split inside the year)"},
        "design": {**detail["design"], "split": f"fit on all NHAMCS 2019 hospitals; the whole of NHAMCS {year} is the test set",
                   "frozen_r": r},
        "table": detail["table"], "metrics": detail["metrics"], "pairwise": detail["pairwise"],
        "criteria_7_4": {k: v["criteria_7_4"] for k, v in detail["table"].items() if "criteria_7_4" in v},
        "secondary_offset_replay": detail["secondary_offset_replay"],
        "exceedance": exceedance,
    }


def evaluate_exceedance(train: pd.DataFrame, rows: pd.DataFrame, settings: dict) -> dict:
    """S7: P(wait > 60) and P(wait > 120) (and the extra 200) from the classifiers fitted on 2019, scored on the test year."""
    ex_settings = settings["exceedance"]
    fold = ex.fit_fold(train, rows, ex_settings)
    n, k = len(rows), len(ex_settings["thresholds"])
    out = {"raw": fold["raw"], "clamped": fold["clamped"], "train_base_rate": np.broadcast_to(fold["train_base_rate"], (n, k))}
    result = ex.analyse(rows, out, ex_settings)
    result["fit"] = {"fitted_on": "NHAMCS 2019 development hospitals (75% fit, 25% held back for the isotonic maps, as in "
                                  "v4_exceedance_check)", "head_kinds": fold["head_kinds"],
                     "n_fit_hospitals": fold["n_fit_hospitals"], "n_cal_hospitals": fold["n_cal_hospitals"],
                     "thresholds_configured": ex_settings["configured_thresholds"], "extra_thresholds": ex_settings["extra_thresholds"]}
    return result


# ------------------------------------------------------------------------------------------------------------ synth_v2
DRY_RUN_SYNTH_MONTHS = (9, 10)


def evaluate_synth_final(frame: pd.DataFrame, cfg: dict, settings: dict, dry_run: bool = False) -> dict:
    """synth_v2 windows m = 11 and 12 (SYNTHETIC): train months < m-1, calibrate month m-1, test month m.
    A dry run uses the development windows m = 9 and 10 instead and refuses months 11-12."""
    registered = sorted(settings["synth"]["roles"]["final_test_months"])
    if tuple(registered) != FINAL_MONTHS:
        raise Refused(6, f"refused: the registered final months are {registered}, expected {list(FINAL_MONTHS)}")
    final = sorted(DRY_RUN_SYNTH_MONTHS if dry_run else registered)
    if dry_run and set(pd.to_datetime(frame["date"]).dt.month) & set(registered):
        raise Refused(6, "refused: a dry run never reads synth_v2 months 11-12")
    ctx = dev.SynthContext(cfg, settings)
    bcfg = dev.synth_cfg_for_backtest(cfg, settings)
    report = run_backtest(dev.synth_factories(ctx), frame, bcfg, first_month=min(final), last_month=max(final), include_legacy=False)
    names = report.settings["windows"]
    if len(names) != len(final):
        raise Refused(6, f"refused: expected the windows for months {final}, got {names}")
    detail = dev.assemble_synth(report.predictions, final, settings, bcfg, ctx, names)
    return {
        "dataset": "synth_v2", "kind": "SYNTHETIC", "label": LABELS["synth_v2"],
        "data": {"n_test_rows": detail["data"]["n_test_rows"], "windows": names, "test_months": final,
                 "train_rule": "months < m-1", "calibration_rule": "month m-1", "test_rule": "month m",
                 "final_months_read": not dry_run, "queue_features": True, "units": detail["data"]["units"],
                 "wait_range_check": detail["wait_range_check"]},
        "design": detail["design"], "table": detail["table"], "metrics": detail["metrics"], "pairwise": detail["pairwise"],
        "criteria_7_4": {k: v["criteria_7_4"] for k, v in detail["table"].items() if "criteria_7_4" in v},
        "block_sensitivity_vs_B0": detail["block_sensitivity_vs_B0"], "secondary_aci_table": detail["secondary_aci_table"],
    }


# ---------------------------------------------------------------------------------------------------- non-regression
def evaluate_nonregression(frame: pd.DataFrame, cfg: dict, settings: dict, v3_record: dict, v3_ledger_reads: int) -> dict:
    """C1 as it is and C1 with the shared layer once on the old synthetic set's months 11-12, against the recorded V3 result."""
    ctx = dev.SynthContext(cfg, settings)
    bcfg = dev.synth_cfg_for_backtest(cfg, settings)
    factories = dev.synth_factories(ctx)
    wanted = {k: factories[k] for k in ("C1_asis", "C1")}
    report = run_backtest(wanted, frame, bcfg, first_month=min(FINAL_MONTHS), last_month=max(FINAL_MONTHS), include_legacy=False)
    pred = report.predictions
    base = pred[pred["candidate"] == "C1_asis"].set_index("record_id")
    order = base.index.to_numpy()
    y = base["actual"].to_numpy(float)
    boot_cfg = settings["synth"]["bootstrap"]
    boot = dev.DayBoot(base["date"].to_numpy(), boot_cfg["block_days"], boot_cfg["resamples"], boot_cfg["seed"])
    groups = np.array([clinic_group(d, w) for d, w in zip(base["department"], base["wing"], strict=True)])
    ref_width = (base["p90"] - base["p10"]).to_numpy(float)
    metrics = {}
    for name in ("C1_asis", "C1"):
        rows = pred[pred["candidate"] == name].set_index("record_id").loc[order]
        metrics[name] = dev.candidate_metrics(rows["p10"].to_numpy(float), rows["p90"].to_numpy(float), rows["p50"].to_numpy(float), y,
                                              boot=boot, groups=groups, units=groups, extra={}, ref_width=ref_width, settings=settings,
                                              group_label="department x wing group", unit_label="unit")
    compare = {}
    for v4_name, v3_name in (("C1_asis", "v2_as_shipped"), ("C1", "v2_as_shipped"), ("C1_asis", "champion"), ("C1", "champion")):
        v3 = v3_record["models"][v3_name]
        m = metrics[v4_name]
        v4 = {"n": m["mae_minutes"]["n_rows"], "mae": m["mae_minutes"]["mean"], "coverage": m["marginal"]["coverage"],
              "mean_width_min": m["width"]["mean"], "underestimation_rate": m["underestimation"]["mean"]}
        old = {"n": v3["n"], "mae": v3["mae"], "coverage": v3["coverage"], "mean_width_min": v3["mean_width_min"],
               "underestimation_rate": v3["underestimation_rate"]}
        compare[f"{v4_name}_vs_V3_{v3_name}"] = {
            "v4": v4, "v3_recorded": old, "difference_v4_minus_v3": {k: v4[k] - old[k] for k in v4 if k != "n"},
            "same_rows": bool(v4["n"] == old["n"])}
    return {
        "dataset": NONREG, "kind": "SYNTHETIC", "label": LABELS[NONREG],
        "data": {"n_test_rows": int(len(order)), "windows": report.settings["windows"], "test_months": list(FINAL_MONTHS),
                 "already_read_in_v3": True, "v3_final_test_run_ledger_entries_for_synthetic": v3_ledger_reads,
                 "v3_record_file": V3_SYNTHETIC_FINAL_REL, "generator_seed": 20261127,
                 "note": "The months 11-12 of this set were already read in V3 (final_test_run, synthetic); this is a non-regression "
                         "check, not an independent test"},
        "design": {"candidates": ["C1 as it is (additive CQR)", "C1 hybrid + shared layer"],
                   "ci": f"95% CI, day-block circular bootstrap (block {boot_cfg['block_days']} days, {boot_cfg['resamples']} "
                         f"resamples, seed {boot_cfg['seed']}); the V3 record used its own settings and a different pipeline "
                         "(online, ACI, refit), so differences are reported factually and not tested"},
        "metrics": metrics, "comparison_with_v3_record": compare,
        "v3_record": {"file": V3_SYNTHETIC_FINAL_REL, "models": {k: v3_record["models"][k] for k in ("champion", "v2_as_shipped")},
                      "months": v3_record["months"]},
        "statement": "reported factually; no selection is made and no improvement is claimed",
    }


# -------------------------------------------------------------------------------------------------------- result file
def finish(result: dict, name: str, context: dict, settings: dict, rerun_reason: str, extra: dict | None = None,
           dry_run: bool = False) -> dict:
    """Common fields of every result file."""
    pooling = {"pooled_with_other_years": False, "pooled_result_file": None}
    if name == "nhamcs2020":
        pooling["statement"] = ("NHAMCS 2020 is the COVID-year stress test: it is reported on its own and is never pooled with "
                                "2021-2022; its results do not change the verdicts for 2021 and 2022 (protocol 10)")
    out = {"stage": "v4_final", "dataset_id": name, "role": ROLES[name], "headline_decision": HEADLINE,
           "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
           "protocol": {"file": PROTOCOL_REL, "sha256": context["protocol_sha256"], "amendment": "V4-2",
                        "latest_ledger_entry": context["protocol_ledger_entry"]},
           "frozen": {"tree_sha256": context["frozen_tree_sha256"], "dev_results_file": DEV_RESULTS_REL,
                      "dev_results_sha256": context["dev_results_sha256"], "selection_frozen_time_utc": context["selection"]["time_utc"]},
           "limits": list(LIMITS), "source_sha256": source_sha256(), "rerun_reason": rerun_reason or None,
           "pooling": pooling, **result,
           "settings": {k: settings[k] for k in ("evaluation", "endpoints", "acceptance", "calibration", "design", "verdict", "synth",
                                                 "candidates") if k in settings},
           "notes": notes_for(name)}
    if extra:
        out.update(extra)
    if dry_run:
        out["dry_run"] = DRY_RUN_TEXT
        out["role"] = f"DRY RUN stand-in for: {ROLES[name]}"
        out["label"] = f"{DRY_RUN_TEXT}. Stand-in for {name}. Underlying data: {out['label']}"
        out["notes"] = [DRY_RUN_TEXT, *out["notes"]]
    return out


def notes_for(name: str) -> list[str]:
    common = [
        HEADLINE_SENTENCE,
        "Every candidate is reported with the same endpoints; section 7.4 is stated per candidate as MET or NOT MET. No eligibility or "
        "choice is derived from the final data.",
        "The point estimate is the median (p50) of each candidate; the headline blend of serving is not applied.",
        "Disclosures registered in Amendment V4-2 (iii) apply unchanged: (a) early_stopping 'auto' for C2-C4 against False for C1 and B0 "
        "on NHAMCS; (b) the queue-physics baseline is mis-scaled for the synthetic generator; (c) synth_v2 has one site, so units and "
        "department x wing groups are the same 9 cells; (d) the offset replay uses the frozen r estimated on all development hospitals; "
        "(e) the static-calibration criteria on synth_v2 fail mainly because of the month-7 regime shift.",
    ]
    if name in YEARS:
        return common + [
            "Hospital-cluster bootstrap intervals are conditional on the fitted calibration (they resample the test year's hospitals "
            "only and understate the uncertainty from which hospitals calibrated).",
            "Hospital key is year:HOSPCODE; codes are reassigned each year and never compared across years. The per-year dictionary "
            "mapping was checked against config/v4/nhamcs_years.yaml before any WAITTIME value was read.",
            "The secondary offset replay assumes exchangeable visit order within a hospital (NHAMCS has no day of month) and models one "
            "deployment per site; it is not the section 7.4 measure.",
            "S7 (Brier score for P(wait > 60) and P(wait > 120)) is descriptive and does not enter any decision.",
            "Metrics are unweighted (individual waits); no survey weights."]
    if name == "synth_v2":
        return common + [
            "Day-block circular bootstrap, block 3 (sensitivity blocks 1 and 7); if a verdict changes with block length it is reported "
            "as 'verdict not robust to block length'.",
            "The secondary ACI replay runs in month order with a feedback delay of 5 rows; the state starts cold at each window."]
    return [HEADLINE_SENTENCE, "Non-regression only: no selection, no claim of improvement."]


def write_result(root: Path, name: str, payload: dict, out_dir: str = OUT_DIR) -> tuple[Path, Path]:
    """JSON first, then the markdown rendered from that JSON. A result file from an earlier run is moved aside, never overwritten."""
    json_path, md_path = result_paths(root, name, out_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    for path in (json_path, md_path):
        if path.exists():
            k = 1
            while path.with_name(f"{path.stem}.superseded_{k}{path.suffix}").exists():
                k += 1
            path.rename(path.with_name(f"{path.stem}.superseded_{k}{path.suffix}"))
    nn.write_json(json_path, payload)
    md_path.write_text(render_md(json.loads(json_path.read_text(encoding="utf-8"))), encoding="utf-8")
    return json_path, md_path


def log_run(root: Path, name: str, payload: dict, json_path: Path, context: dict, rerun_reason: str) -> dict:
    """Append the ledger event (the very last step, after both result files exist)."""
    entries = ledger.read(root)
    data = payload["data"]
    details = {"dataset": name, "result_file": f"{OUT_DIR}/{name}.json", "result_file_sha256": ledger.file_sha256(json_path),
               "rows": data.get("n_rows", data.get("n_test_rows")), "hospitals": data.get("n_hospitals"),
               "protocol_sha256": context["protocol_sha256"], "frozen_tree_sha256": context["frozen_tree_sha256"],
               "source_sha256": payload["source_sha256"], "headline_decision": "B0, no candidate adopted (not changed by final results)"}
    if name == NONREG:
        details["dataset"] = NONREG_DATASET
        event, months = "non_regression_run", list(FINAL_MONTHS)
    else:
        event, months = "v4_final_run", list(FINAL_MONTHS) if name == "synth_v2" else []
        if ledger_runs(entries, name):                    # the ledger refuses a second event for a data set: a rerun is its own name
            details["dataset"] = f"{name}#rerun{len(ledger_runs(entries, name))}"
            details["rerun_of"] = name
    if rerun_reason:
        details["rerun_reason"] = rerun_reason
    reason = f"V4 final stage: {name} read once" + (f"; rerun: {rerun_reason}" if rerun_reason else "")
    try:
        return ledger.append(event, sha256_of_protocol=context["protocol_sha256"], sha256_frozen_tree=context["frozen_tree_sha256"],
                             months_read=months, reason=reason, root=root, details=details)
    except ValueError as err:
        raise Refused(6, f"the ledger refused the event after the result files were written: {err}") from None


# ---------------------------------------------------------------------------------------------------------------- run
class Runtime:
    """What one invocation keeps between data sets: the 2019 fits and the frozen r."""

    def __init__(self, root: Path, settings: dict, backend: Backend, frozen_r: dict | None, dry_run: bool = False):
        self.root, self.settings, self.backend, self.dry_run = root, settings, backend, dry_run
        self._frozen_r, self._fit = frozen_r, None

    @property
    def r(self) -> dict:
        if self._frozen_r is None:
            try:
                self._frozen_r = dev.load_frozen_r(self.root, self.settings)
            except dev.Refused as refusal:
                raise Refused(2, str(refusal)) from None
            except FileNotFoundError:
                raise Refused(2, f"refused: the frozen r file {self.settings['frozen_r_file']} is missing") from None
        return self._frozen_r

    def fit(self) -> DevelopmentFit:
        if self._fit is None:
            self._fit = DevelopmentFit(self.backend.nhamcs_development(), self.settings)
        return self._fit


def run_dataset(name: str, rt: Runtime, context: dict, rerun_reason: str = "") -> dict:
    settings = rt.settings
    if name in YEARS:
        year = nhamcs.BASE_YEAR if rt.dry_run else YEARS[name]      # a dry run uses NHAMCS 2019 as the stand-in test year
        rt.backend.check_mapping(year)                       # MappingError (exit 4) BEFORE WAITTIME is read; no result file
        r = rt.r
        fit = rt.fit()
        rows = prepare_year_frame(rt.backend.nhamcs_year(year, rt.root), year)
        result = evaluate_nhamcs_year(fit, rows, settings, r["r"], year)
        extra = {"frozen_r": r}
    elif name == "synth_v2":
        frame, cfg = rt.backend.synth_final(rt.root)
        result = evaluate_synth_final(frame, cfg, settings, dry_run=rt.dry_run)
        extra = None
    else:
        frame, cfg = rt.backend.old_synthetic(rt.root)
        record_path = rt.root / V3_SYNTHETIC_FINAL_REL
        v3_reads = sum(1 for e in ledger.read(rt.root) if e.get("event") == "final_test_run" and str(e.get("reason", "")).startswith("synthetic:"))
        result = evaluate_nonregression(frame, cfg, settings, json.loads(record_path.read_text(encoding="utf-8")), v3_reads)
        extra = {"v3_record_sha256": ledger.file_sha256(record_path)}
    payload = finish(result, name, context, settings, rerun_reason, extra, dry_run=rt.dry_run)
    if rt.dry_run:                                                  # no ledger event, no exit-3 marker, never results/v4/final
        json_path, _ = write_result(rt.root, name, payload, DRYRUN_DIR)
        return {"dataset": name, "dry_run": True, "result_file": str(json_path),
                "rows": payload["data"].get("n_rows", payload["data"].get("n_test_rows"))}
    json_path, _ = write_result(rt.root, name, payload)             # files first ...
    entry = log_run(rt.root, name, payload, json_path, context, rerun_reason)       # ... the ledger event last
    return {"dataset": name, "result_file": str(json_path), "ledger_event": entry["event"], "rows": entry["details"]["rows"]}


# --------------------------------------------------------------------------------------------------------------- render
def _slice_block(result: dict, title: str, getter, ids: list[str]) -> list[str]:
    return ["", title, ""] + dev._slice_matrix(result, getter, ids)


def render_md(r: dict) -> str:
    """Markdown from the result JSON only: no number is typed by hand."""
    p, ci = dev._p, dev._ci
    lines = ([f"# {r['dry_run']}", ""] if r.get("dry_run") else []) + [
             f"# V4 final result: {r['dataset_id']}", "", f"**{r['label']}**", "", f"Role: {r['role']}.", "",
             f"**{r['headline_decision']['statement']}**", "",
             f"Headline decision (pre-registered): {r['headline_decision']['candidate']}, "
             f"{r['headline_decision']['outcome']}. Changed by final results: "
             f"{'yes' if r['headline_decision']['changed_by_final_results'] else 'no'}.", "",
             f"Protocol: `{r['protocol']['file']}` sha256 {r['protocol']['sha256']} (Amendment {r['protocol']['amendment']}). "
             f"Frozen tree sha256 {r['frozen']['tree_sha256']}. Result created {r['created_utc']}."]
    if r.get("rerun_reason"):
        lines += ["", f"RERUN. Reason logged: {r['rerun_reason']}"]
    if not r["pooling"]["pooled_with_other_years"] and "statement" in r["pooling"]:
        lines += ["", f"**{r['pooling']['statement']}.**"]
    lines += ["", "## Limits (protocol section 1)", ""] + [f"- {t}" for t in r["limits"]]
    if r["dataset_id"] == NONREG:
        lines += render_nonregression(r)
    else:
        lines += render_comparison(r, p, ci)
    lines += ["", "## Notes", ""] + [f"- {t}" for t in r["notes"]]
    lines += ["", "## Source files imported (sha256)", ""] + [f"- `{k}`: {v}" for k, v in r["source_sha256"].items()]
    return "\n".join(lines) + "\n"


def render_comparison(r: dict, p, ci) -> list[str]:
    real = r["kind"] == "REAL"
    unit = "hospital" if real else "unit"
    group = "triage group" if real else "department x wing group"
    d = r["data"]
    lines = ["", "## Data", ""]
    if real:
        lines += [f"Rows: {d['n_rows']}. Hospitals: {d['n_hospitals']}. {d['test_set']}. Fitted on {d['fit_on']}.",
                  f"Hospital key: {d['hospital_key']}. Waits outside [{d['wait_range_check']['allowed'][0]}, "
                  f"{d['wait_range_check']['allowed'][1]}]: {d['wait_range_check']['n_outside']}.",
                  "Visits by triage group: " + ", ".join(f"{k}: {v}" for k, v in d["triage_counts"].items()) + "."]
    else:
        lines += [f"Test rows: {d['n_test_rows']}. Windows: {', '.join(d['windows'])} (train months < m-1, calibrate month m-1, test "
                  f"month m). {d['units']}."]
    lines += ["", f"Confidence intervals: {r['design']['ci']}. MAE is the MAE of the median in minutes. 'vs B0' is the paired "
              "difference in absolute error (negative = better than B0), its relative change in MAE and the section 6 verdict (BETTER "
              "needs the CI entirely below zero AND at least 5% relative MAE gain). The verdicts are descriptive; no candidate is adopted.",
              "", "## All candidates (S1-S6)", "",
              f"| candidate | MAE min [CI] | vs B0: diff min [CI], rel. change, verdict | S1 under-estimation > 15 min [CI] | S2 marginal "
              f"coverage [CI] (band 0.78-0.85) | S3 worst {group} (n >= 100) | S4 {unit}s below 0.60 (median rows per {unit}) | "
              "S5 mean width min (ratio vs C1 as it is) | S6 interval score [CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for row in r["table"].values():
        if "marginal" not in row:
            lines.append(f"| {row['name']} | {ci(row['mae_minutes'])} | {dev._vs(row['vs_B0'])} | {ci(row['underestimation'], 3)} | "
                         "no interval | no interval | no interval | no interval | no interval |")
            continue
        m, u, w = row["marginal"], row["units"], row["width"]
        lines.append(f"| {row['name']} | {ci(row['mae_minutes'])} | {dev._vs(row['vs_B0'])} | {ci(row['underestimation'], 3)} | "
                     f"{m['coverage']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}] ({'in band' if m['in_band'] else 'OUT of band'}) | "
                     f"{dev._worst(row['worst_group'])} | {p(u['share_below_floor'])} ({u['median_rows_per_hospital']:.0f}; "
                     f"{u['n_hospitals']} {unit}s) | {w['mean']:.1f} ({w['mean_ratio_vs_c1_as_is']:.2f}) | {ci(row['interval_score'], 1)} |")
    lines += ["", "## Section 7.4 criteria per candidate (stated factually; not used to choose anything here)", "",
              f"| candidate | worst {group} >= 0.75 | marginal in [0.78, 0.85] | {unit}s below 0.60 <= 10% | verdict |", "|---|---|---|---|---|"]
    for k, c in r["criteria_7_4"].items():
        w, m, h = c["worst_group"], c["marginal_coverage"], c["units_below_floor"]
        wv = f"{w['value']:.3f}" if w["value"] is not None else "none with n >= 100"
        lines.append(f"| {r['table'][k]['name']} | {wv} ({'MET' if w['met'] else 'NOT MET'}) | {m['value']:.3f} "
                     f"({'MET' if m['met'] else 'NOT MET'}) | {p(h['value'])} ({'MET' if h['met'] else 'NOT MET'}) | {c['verdict']} |")
    names = list(r["pairwise"])
    lines += ["", "## Pairwise verdicts on MAE (row vs column; section 6; descriptive)", "", "| vs | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for a, row in r["pairwise"].items():
        lines.append(f"| {a} | " + " | ".join("-" if b == a else row[b]["verdict"] for b in names) + " |")
    ids = [i for i in r["table"] if "marginal" in r["table"][i]]
    lines += ["", "## Subgroups (coverage of the 80% range; every slice shows n; n < 30 is 'insufficient evidence')"]
    lines += _slice_block(r, f"By {group}:", lambda m: m["groups"], ids)
    if real:
        lines += _slice_block(r, "By region:", lambda m: m["extra_slices"]["region"], ids)
    else:
        lines += _slice_block(r, "By test window (month):", lambda m: m["extra_slices"]["window"], ids)
    lines += _slice_block(r, "By true-wait band (conditional on the outcome: shows where misses sit; not a calibration test, and no "
                             "method can guarantee it):", lambda m: m["by_true_wait_band"], ids)
    lines += ["", f"Spread of coverage across {unit}s (min / median / max of per-{unit} coverage; share below 0.60):", "",
              f"| candidate | {unit}s | min | median | max | share below 0.60 | median rows per {unit} |", "|---|---|---|---|---|---|---|"]
    for i in ids:
        u = r["metrics"][i]["units"]
        lines.append(f"| {r['table'][i]['name']} | {u['n_hospitals']} | {u['min']:.3f} | {u['median']:.3f} | {u['max']:.3f} | "
                     f"{p(u['share_below_floor'])} | {u['median_rows_per_hospital']:.0f} |")
    lines += render_secondary(r, p, ci)
    return lines


def render_secondary(r: dict, p, ci) -> list[str]:
    if r["kind"] != "REAL":
        lines = ["", "## SECONDARY (synthetic): shared layer with bounded ACI replayed in month order", "",
                 "| candidate | S2 marginal coverage [CI] | S3 worst group | S4 units below 0.60 | mean width min | interval score [CI] | "
                 "ACI bound hits (per window) |", "|---|---|---|---|---|---|---|"]
        for k, row in r["secondary_aci_table"].items():
            m, u = row["marginal"], row["units"]
            hits = ", ".join(str(v) for v in row["bound_hits_by_window"].values()) or "n/a"
            lines.append(f"| {k} + bounded ACI | {m['coverage']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}] | {dev._worst(row['worst_group'])} | "
                         f"{p(u['share_below_floor'])} | {row['width']['mean']:.1f} | {ci(row['interval_score'], 1)} | {hits} |")
        lines += ["", "## Verdict robustness to block length (candidate vs B0, MAE)", "",
                  "| candidate | block 1 | block 3 | block 7 | statement |", "|---|---|---|---|---|"]
        for k, s in r["block_sensitivity_vs_B0"].items():
            lines.append(f"| {k} | {s['runs']['1']['verdict']} | {s['runs']['3']['verdict']} | {s['runs']['7']['verdict']} | {s['statement']} |")
        return lines
    sec = r["secondary_offset_replay"]
    lines = ["", "## SECONDARY: per-hospital offset replay (Amendment V4-1 (iii)); not used for any choice", "",
             f"Frozen r = {sec['r']:.4f}. Per-hospital state starts empty; offset, then Mondrian margin, then bounded ACI; visits in a fixed "
             "seeded order (assumes exchangeable visit order within a hospital; one deployment per site). MAE with offsets against the "
             "same candidate without offsets (paired, negative = offsets help):", "",
             "| candidate | MAE without offsets [CI] | MAE with offsets [CI] | paired difference [CI], verdict | coverage with offsets + ACI | "
             "hospitals below 0.60 (without / offsets / offsets + ACI) |", "|---|---|---|---|---|---|"]
    for k, s in sec["table"].items():
        pw, h = s["paired_with_vs_without"], s["share_hospitals_below_floor"]
        lines.append(f"| {dev.CANDIDATE_NAMES[k]} | {ci(s['mae_without_offsets'])} | {ci(s['mae_with_offsets'])} | "
                     f"{pw['delta']:+.3f} [{pw['ci_low']:+.3f}, {pw['ci_high']:+.3f}], {-100 * pw['relative_improvement']:+.1f}%, {pw['verdict']} | "
                     f"{s['coverage_with_offsets_and_aci']['coverage']:.3f} | {p(h['without'])} / {p(h['offsets'])} / {p(h['offsets_aci'])} |")
    e = r["exceedance"]
    lines += ["", "## S7: Brier score of P(wait > t) (descriptive; classifiers fitted on NHAMCS 2019)", "",
              f"{e['bootstrap']['label']}. Reference = the 2019 base rate used as a constant probability. Brier skill = 1 - Brier / "
              "Brier of the reference.", "",
              "| threshold | configured | n | n above | base rate | Brier raw [CI] | Brier clamped [CI] | Brier reference [CI] | skill clamped [CI] | AUC clamped [CI] |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for t in e["thresholds"].values():
        sk, auc = t["brier_skill_clamped"], t["auc_clamped"]
        skill = "n/a" if sk["value"] is None else f"{sk['value']:+.3f} [{sk['ci_low']:+.3f}, {sk['ci_high']:+.3f}]"
        lines.append(f"| P(wait > {t['threshold_minutes']:g}) | {'yes' if t['configured'] else 'extra'} | {t['n']} | {t['n_positive']} | "
                     f"{t['base_rate']:.3f} | {ci(t['brier']['raw'], 4)} | {ci(t['brier']['clamped'], 4)} | "
                     f"{ci(t['brier']['reference_train_base_rate'], 4)} | {skill} | {ci(auc, 3, 'value')} |")
    for t in e["thresholds"].values():
        if not t["configured"]:
            continue
        lines += ["", f"Reliability by decile of predicted probability (clamped), P(wait > {t['threshold_minutes']:g}):", "",
                  "| decile | n | mean predicted | observed rate | min predicted | max predicted |", "|---|---|---|---|---|---|"]
        lines += [f"| {d['decile']} | {d['n']} | {d['mean_predicted']:.3f} | {d['observed_rate']:.3f} | {d['min_predicted']:.3f} | "
                  f"{d['max_predicted']:.3f} |" for d in t["reliability_clamped"]]
    return lines


def render_nonregression(r: dict) -> list[str]:
    d = r["data"]
    lines = ["", "## Data", "", f"Test rows: {d['n_test_rows']}. Windows: {', '.join(d['windows'])}. {d['note']}.",
             f"V3 ledger entries `final_test_run` for the synthetic set: {d['v3_final_test_run_ledger_entries_for_synthetic']}. "
             f"Recorded V3 result: `{d['v3_record_file']}`.", "", r["design"]["ci"] + ".", "",
             "## V4 candidates on the old synthetic set, next to the recorded V3 result", "",
             "| comparison | rows (V4 / V3) | MAE V4 | MAE V3 | diff | coverage V4 | coverage V3 | diff | width V4 | width V3 | diff | "
             "under-estimation V4 | V3 | diff |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, c in r["comparison_with_v3_record"].items():
        a, b, df = c["v4"], c["v3_recorded"], c["difference_v4_minus_v3"]
        lines.append(f"| {label} | {a['n']} / {b['n']} | {a['mae']:.2f} | {b['mae']:.2f} | {df['mae']:+.2f} | {a['coverage']:.3f} | "
                     f"{b['coverage']:.3f} | {df['coverage']:+.3f} | {a['mean_width_min']:.1f} | {b['mean_width_min']:.1f} | "
                     f"{df['mean_width_min']:+.1f} | {a['underestimation_rate']:.3f} | {b['underestimation_rate']:.3f} | "
                     f"{df['underestimation_rate']:+.3f} |")
    lines += ["", "V4 C1 as it is and C1 with the shared layer are static (calibrated on month m-1, no online learning, no refit); the "
              "V3 champion and v2_as_shipped are online candidates with ACI. The differences above come from both the data set "
              "being the same and the pipelines being different, and are reported factually.", "",
              "## V4 endpoints on the old synthetic set (SYNTHETIC)", "",
              "| candidate | MAE min [CI] | S1 under-estimation [CI] | S2 coverage [CI] | S3 worst department x wing | S5 mean width | "
              "S6 interval score [CI] |", "|---|---|---|---|---|---|---|"]
    for k, m in r["metrics"].items():
        mg = m["marginal"]
        lines.append(f"| {dev.CANDIDATE_NAMES[k]} | {dev._ci(m['mae_minutes'])} | {dev._ci(m['underestimation'], 3)} | "
                     f"{mg['coverage']:.3f} [{mg['ci_low']:.3f}, {mg['ci_high']:.3f}] | {dev._worst(m['worst_group'])} | "
                     f"{m['width']['mean']:.1f} | {dev._ci(m['interval_score'], 1)} |")
    lines += ["", r["statement"] + "."]
    return lines


# ---------------------------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None, *, root: Path | None = None, backend: Backend | None = None,
         settings: dict | None = None, frozen_r: dict | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=CHOICES, required=True)
    parser.add_argument("--rerun-reason", default="")
    parser.add_argument("--dry-run", action="store_true",
                        help="exercise the full code path on DEVELOPMENT data only (NHAMCS 2019 as the stand-in year, synth_v2 windows "
                             "9 and 10); writes only results/v4/final_dryrun/, appends no ledger event, skips the order and exit-3 checks")
    args = parser.parse_args(argv)
    root = Path(root) if root else project_root()
    requested = expand(args.dataset)
    try:
        context = check_frozen(root)                                         # exit 2 (a), (b), (c)
        if not args.dry_run:
            check_order(requested, ledger.read(root))                        # exit 2 (d)
            check_not_run(requested, root, args.rerun_reason.strip())        # exit 3
        default_backend = DryRunBackend() if args.dry_run else Backend()
        rt = Runtime(root, settings if settings is not None else load_settings(root), backend or default_backend, frozen_r,
                     dry_run=args.dry_run)
        with sealed_guard() if args.dry_run else contextlib.nullcontext():
            for name in requested:
                done = run_dataset(name, rt, context, args.rerun_reason.strip())
                print(json.dumps(done))
                print(DRY_RUN_TEXT if args.dry_run else HEADLINE_SENTENCE)
        return 0
    except Refused as refusal:
        print(str(refusal), file=sys.stderr)
        return refusal.code
    except nhamcs.MappingError as err:
        print(f"refused (exit 4): {err}. Stopped before WAITTIME was read; no result file was written.", file=sys.stderr)
        return 4
    except FileNotFoundError as err:
        print(f"a data file is not on this machine: {err}", file=sys.stderr)
        return 5
    except PermissionError as err:                                           # the dry-run guard (or the ledger guard) refused a path
        print(f"refused: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
