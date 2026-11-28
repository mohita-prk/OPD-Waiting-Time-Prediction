"""One place that says which data and settings an evaluation run uses, so selection and the final test agree.

``real``          data/v2/labelled.csv (the project's 1,300 labelled rows) with the evaluation settings in config/data.yaml
``synthetic``     data/synth/synthetic_clean.csv (SYNTHETIC) with the evaluation settings derived from its roles
``synthetic_v2``  data/synth_v2/synthetic_v2_clean.csv (SYNTHETIC, realistic noise shape). Months come from the roles in
                  config/synth_v2.yaml: 1-6 tune, 7-10 select, 11-12 FINAL. Final months are returned only with
                  ``stage='final'``.
``nhamcs2019``    NHAMCS 2019 (REAL): DEVELOPMENT ONLY, never a final test set.
``nhamcs2020``..  NHAMCS 2020, 2021, 2022 (REAL): FINAL data. Refused unless ``stage='final'`` AND the ledger already holds
                  ``protocol_registered_v4``.

Model settings (tuned hyperparameters, calendar features) come from the champion's manifest for the project's own data
sets, so the synthetic run tests the same method with the same settings and no extra tuning on synthetic data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from opd.config import load_config, project_root
from opd.evaluation import ledger

DATASETS = ("real", "synthetic")                         # unchanged: the V3 runners use these as command-line choices
NHAMCS_YEARS = {"nhamcs2019": 2019, "nhamcs2020": 2020, "nhamcs2021": 2021, "nhamcs2022": 2022}
DEVELOPMENT_ONLY = ("nhamcs2019",)
FINAL_ONLY = ("nhamcs2020", "nhamcs2021", "nhamcs2022")
DATASETS_V4 = DATASETS + ("synthetic_v2",) + tuple(NHAMCS_YEARS)
STAGES = ("development", "final")


def synthetic_v2_roles(root: Path | None = None) -> dict:
    from opd.data.synthetic_v2 import load_synth_v2_config

    return load_synth_v2_config(root or project_root())["roles"]


def _synthetic_v2(root: Path, stage: str, months: list[int] | None, ledger_root: Path | None) -> tuple[pd.DataFrame, dict]:
    from opd.cli.benchmark import configure_from_champion
    from opd.data.synthetic import evaluation_overrides
    from opd.data.synthetic_v2 import load_synth_v2_config

    synth_cfg = load_synth_v2_config(root)
    final_months = sorted(synth_cfg["roles"]["final_test_months"])
    wanted = sorted(set(months)) if months is not None else None
    asks_final = any(m in final_months for m in wanted) if wanted is not None else stage == "final"
    if asks_final and stage != "final":
        raise ledger.FinalAccessError(
            f"synthetic_v2 months {final_months} are final-test data: they can only be read with stage='final'")
    cfg = configure_from_champion(load_config(root), root)
    cfg["evaluation"].update(evaluation_overrides(synth_cfg))
    frame = pd.read_csv(root / "data" / "synth_v2" / "synthetic_v2_clean.csv")
    month = pd.to_datetime(frame["date"]).dt.month
    if wanted is not None:
        frame = frame[month.isin(wanted)]
    elif stage != "final":
        frame = frame[~month.isin(final_months)]            # development view: the final months are simply not there
    return frame.reset_index(drop=True), cfg


def load_dataset(name: str, root: Path | None = None, *, stage: str = "development",
                 ledger_root: Path | None = None, months: list[int] | None = None) -> tuple[pd.DataFrame, dict]:
    """Return ``(frame, config)`` for the named data set.

    ``stage`` is 'development' (default) or 'final'. ``real`` and ``synthetic`` behave exactly as before. ``months`` (only
    for ``synthetic_v2``) restricts the calendar months returned; asking for a final-role month outside stage='final' raises
    ``FinalAccessError``. ``ledger_root`` is where the ledger is read from (default: the project's own).
    """
    from opd.cli.benchmark import configure_from_champion
    from opd.data.synthetic import evaluation_overrides, load_synth_config

    if name not in DATASETS_V4:
        raise ValueError(f"unknown data set {name!r}; expected one of {DATASETS_V4}")
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    root = root or project_root()
    if name == "synthetic_v2":
        return _synthetic_v2(root, stage, months, ledger_root if ledger_root is not None else root)
    if name in NHAMCS_YEARS:
        from opd.data import nhamcs

        year = NHAMCS_YEARS[name]
        if name in DEVELOPMENT_ONLY and stage == "final":
            raise ledger.FinalAccessError(f"{name} is development data and is never a final test set")
        if name in FINAL_ONLY:                         # refuse here, before any file is opened
            ledger.require_final_access(name, stage, ledger_root if ledger_root is not None else root)
        visits = nhamcs.load_visits(year=year, stage=stage, ledger_root=ledger_root if ledger_root is not None else root)
        return visits, {"dataset": name, "year": year, "stage": stage}
    cfg = configure_from_champion(load_config(root), root)
    if name == "real":
        return pd.read_csv(root / cfg["paths"]["work_dir"] / "labelled.csv"), cfg
    cfg["evaluation"].update(evaluation_overrides(load_synth_config(root)))
    return pd.read_csv(root / "data" / "synth" / "synthetic_clean.csv"), cfg
