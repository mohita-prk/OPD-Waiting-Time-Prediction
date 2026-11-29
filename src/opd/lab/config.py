"""Loader for ``config/lab.yaml`` (all constants of the lab live there)."""

from __future__ import annotations

from pathlib import Path

import yaml

from opd.config import project_root

CONTROL_NAMES = ("rows", "avg_queue", "noise_sd", "surge_share", "doctors_mean", "wings", "avg_consult", "seed")


def load_lab_config(root: Path | None = None) -> dict:
    """The lab constants. ``controls.rows`` gets its min and max from ``limits`` (one source for those two numbers)."""
    path = (root or project_root()) / "config" / "lab.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if tuple(cfg["controls"]) != CONTROL_NAMES:
        raise ValueError(f"config/lab.yaml must declare exactly these controls, in order: {', '.join(CONTROL_NAMES)}")
    cfg["controls"]["rows"].update(min=cfg["limits"]["rows_min"], max=cfg["limits"]["rows_max"])
    return cfg
