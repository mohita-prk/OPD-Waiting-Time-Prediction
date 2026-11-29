"""Model packaging: a model directory = model file + ``manifest.json`` with an integrity hash.

The API loads a model from nothing but this directory, so shipping a new model never needs a new
container image. The loader refuses a model whose file does not match the recorded SHA-256.
"""

from __future__ import annotations

import hashlib
import platform
import warnings
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from opd.interfaces import Manifest

MANIFEST_NAME = "manifest.json"
MODEL_FILE = "model.joblib"
FALLBACK_FILE = "fallback.joblib"
EXCEEDANCE_FILE = "exceedance.joblib"       # V4: P(wait > t) model (optional)


class ModelIntegrityError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def current_environment() -> dict[str, str]:
    """The library versions a model file depends on. joblib/pickle files are not portable across versions."""
    return {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "joblib": joblib.__version__}


def feature_ranges(frame: pd.DataFrame, columns: list[str]) -> dict[str, list[float]]:
    """Observed min/max of each numeric input; the API warns when a request leaves this range."""
    return {c: [float(frame[c].min()), float(frame[c].max())] for c in columns}


def write_model_dir(directory: Path, model: object, *, kind: str, version: str, data_sha256: str,
                    metrics: dict[str, float], ranges: dict[str, list[float]],
                    calibration: str | None = None, fallback_model: object | None = None,
                    config: dict | None = None, gate_passed: bool | None = None,
                    fallback_calibration: str | None = None,
                    exceedance_model: object | None = None) -> Manifest:
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / MODEL_FILE
    joblib.dump(model, artifact)
    fallback_hash = None
    if fallback_model is not None:
        joblib.dump(fallback_model, directory / FALLBACK_FILE)
        fallback_hash = file_sha256(directory / FALLBACK_FILE)
    exceedance_hash = None
    if exceedance_model is not None:
        joblib.dump(exceedance_model, directory / EXCEEDANCE_FILE)
        exceedance_hash = file_sha256(directory / EXCEEDANCE_FILE)
    calibration_hash = None
    if calibration is not None and (directory / calibration).is_file():
        calibration_hash = file_sha256(directory / calibration)
    manifest = Manifest(
        version=version,
        kind=kind,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        artifact=MODEL_FILE,
        artifact_sha256=file_sha256(artifact),
        data_sha256=data_sha256,
        metrics={k: float(v) for k, v in metrics.items()},
        feature_ranges=ranges,
        calibration=calibration,
        fallback=FALLBACK_FILE if fallback_model is not None else None,
        fallback_sha256=fallback_hash,
        config=config or {},
        environment=current_environment(),
        gate_passed=gate_passed,
        calibration_sha256=calibration_hash,
        fallback_calibration=fallback_calibration if (fallback_calibration and (directory / fallback_calibration).is_file())
        else None,
        exceedance=EXCEEDANCE_FILE if exceedance_model is not None else None,
        exceedance_sha256=exceedance_hash,
    )
    (directory / MANIFEST_NAME).write_text(manifest.to_json(), encoding="utf-8")
    return manifest


def read_manifest(directory: Path) -> Manifest:
    return Manifest.from_json((directory / MANIFEST_NAME).read_text(encoding="utf-8"))


def check_environment(manifest: Manifest) -> None:
    """Refuse a model built with another scikit-learn: cross-version loading is not supported.

    Manifests written before v3 carry no environment record and are not checked.
    """
    built = manifest.environment.get("sklearn")
    if built is not None and built != sklearn.__version__:
        raise ModelIntegrityError(f"model was built with scikit-learn {built}, this process runs "
                                  f"{sklearn.__version__}; rebuild the model or the image")


def verify_calibration(directory: Path, manifest: Manifest) -> None:
    """The calibration set sets the width of every prediction range, so it is hash-checked like the model."""
    if manifest.calibration and manifest.calibration_sha256:
        path = directory / manifest.calibration
        if not path.is_file() or file_sha256(path) != manifest.calibration_sha256:
            raise ModelIntegrityError(f"{path} is missing or does not match the hash in its manifest")


def _safe_load(path: Path) -> object:
    """``joblib.load`` with a version-inconsistency warning turned into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            return joblib.load(path)
        except InconsistentVersionWarning as warning:
            raise ModelIntegrityError(f"{path} was built with a different scikit-learn: {warning}") from warning


def load_model_dir(directory: Path) -> tuple[object, Manifest]:
    """Load the model after checking hashes and library versions. Only load directories you produced yourself."""
    manifest = read_manifest(directory)
    artifact = directory / manifest.artifact
    if file_sha256(artifact) != manifest.artifact_sha256:
        raise ModelIntegrityError(f"{artifact} does not match the hash in its manifest")
    check_environment(manifest)
    verify_calibration(directory, manifest)
    return _safe_load(artifact), manifest


def load_fallback(directory: Path) -> object:
    """Load the fallback model (hash-checked). Raises if the manifest lists none."""
    manifest = read_manifest(directory)
    if manifest.fallback is None:
        raise ModelIntegrityError(f"{directory} has no fallback model")
    path = directory / manifest.fallback
    if file_sha256(path) != manifest.fallback_sha256:
        raise ModelIntegrityError(f"{path} does not match the hash in its manifest")
    check_environment(manifest)
    return _safe_load(path)


def load_exceedance(directory: Path) -> object | None:
    """Load the exceedance model (hash-checked), or None when the manifest lists none (every model before V4)."""
    manifest = read_manifest(directory)
    if manifest.exceedance is None:
        return None
    path = directory / manifest.exceedance
    if not path.is_file() or file_sha256(path) != manifest.exceedance_sha256:
        raise ModelIntegrityError(f"{path} is missing or does not match the hash in its manifest")
    check_environment(manifest)
    return _safe_load(path)
