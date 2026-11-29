"""Configuration loading shared by every module.

Settings live in three files, one per owner: ``config/data.yaml`` (Mohita),
``config/model.yaml`` (Harsh) and ``config/serving.yaml`` (Rohan). They are merged into one
dictionary so code can read ``cfg["cleaning"]``, ``cfg["model"]`` or ``cfg["serving"]``.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILES = ("data.yaml", "model.yaml", "serving.yaml")

# Profiles. "v3" (the default) is exactly the original configuration, so V3 results reproduce. "v4" overlays
# config/v4/data.yaml and config/v4/serving.yaml on top of it. The profile is chosen explicitly: either the
# ``profile=`` argument of ``load_config`` or the environment variable OPD_PROFILE=v4. Nothing else selects it.
PROFILE_ENV = "OPD_PROFILE"
PROFILES = ("v3", "v4")
DEFAULT_PROFILE = "v3"


def project_root() -> Path:
    """Repository root, independent of the current working directory."""
    return Path(__file__).resolve().parents[2]


def _merge(into: dict[str, Any], other: dict[str, Any], source: str) -> None:
    for key, value in other.items():
        if key in into:
            raise ValueError(f"Config key '{key}' is defined in more than one file (see {source})")
        into[key] = value


def active_profile(profile: str | None = None) -> str:
    """The explicit ``profile`` if given, else ``$OPD_PROFILE``, else ``"v3"``. Unknown names are an error."""
    chosen = (profile or os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE).strip().lower()
    if chosen not in PROFILES:
        raise ValueError(f"Unknown profile '{chosen}' (expected one of {PROFILES})")
    return chosen


def is_v4(cfg: dict[str, Any]) -> bool:
    """True for a configuration loaded with the V4 profile (a V3 configuration has no ``profile`` key)."""
    return cfg.get("profile") == "v4"


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _apply_v4(merged: dict[str, Any], root: Path) -> None:
    """Overlay the V4 constants. ``config/v4/data.yaml`` (cleaning, ranges, quarantine_reason_codes) and the flat
    ``config/v4/serving.yaml`` update the matching V3 sections key by key; V3 keys the overlay does not name stay."""
    data = _read_yaml(root / "config" / "v4" / "data.yaml")
    merged["cleaning"] = {**merged.get("cleaning", {}), **data.get("cleaning", {})}
    for key, value in data.items():
        if key != "cleaning":
            merged[key] = value
    merged["serving"] = {**merged.get("serving", {}), **_read_yaml(root / "config" / "v4" / "serving.yaml")}
    merged["profile"] = "v4"


def load_config(root: Path | None = None, profile: str | None = None) -> dict[str, Any]:
    """Load and merge all config files. A top-level key may appear in only one file.

    ``profile`` (or OPD_PROFILE) selects "v3" (default, unchanged) or "v4" (V4 overlay, see above).
    """
    root = root or project_root()
    merged: dict[str, Any] = {}
    for name in CONFIG_FILES:
        _merge(merged, _read_yaml(root / "config" / name), name)
    if active_profile(profile) == "v4":
        _apply_v4(merged, root)
    return merged


@lru_cache(maxsize=4)
def _cached(root: str, profile: str) -> dict[str, Any]:
    return load_config(Path(root), profile)


def cached_config(profile: str | None = None, root: Path | None = None) -> dict[str, Any]:
    """A cheap, process-wide copy of the configuration for hot paths (request validation). Returns a deep copy."""
    return copy.deepcopy(_cached(str(root or project_root()), active_profile(profile)))
