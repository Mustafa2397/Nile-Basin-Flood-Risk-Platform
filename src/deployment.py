"""Model persistence and a lightweight model registry.

Wraps ``joblib`` (sklearn artifacts) and JSON (metadata) behind a small
``ModelRegistry`` so the rest of the code never touches raw file paths. Also
records a metadata document (version, timestamp, metrics, feature names) that
travels with the artifacts for full reproducibility.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from .utils import CONFIG, get_logger, load_json, save_json

logger = get_logger(__name__)

#: Canonical artifact filenames within ``models/``.
ARTIFACTS = {
    "idf_regressor": "idf_intensity_model.joblib",
    "pmp_regressor": "pmp_model.joblib",
    "flood_classifier": "flood_classifier.joblib",
    "flood_scaler": "flood_scaler.joblib",
    "forecast_xgb": "forecast_xgb.joblib",
    "forecast_preprocessor": "forecast_preprocessor.joblib",
    "lstm_checkpoint": "lstm_forecaster.ckpt",
    "metadata": "metadata.json",
}


class ModelRegistry:
    """Persist and retrieve trained artifacts from the ``models/`` directory.

    Args:
        directory: Override the default models directory (mainly for tests).
    """

    def __init__(self, directory: Optional[Path] = None) -> None:
        self.dir = Path(directory) if directory else CONFIG.paths.models
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- paths ------------------------------------------------------------- #
    def path(self, key: str) -> Path:
        """Return the absolute path for a registered artifact key.

        Raises:
            KeyError: If ``key`` is not a known artifact.
        """
        if key not in ARTIFACTS:
            raise KeyError(f"Unknown artifact key '{key}'. Known: {list(ARTIFACTS)}")
        return self.dir / ARTIFACTS[key]

    def exists(self, key: str) -> bool:
        """Return whether the artifact for ``key`` is present on disk."""
        return self.path(key).exists()

    # -- sklearn / joblib -------------------------------------------------- #
    def save(self, key: str, obj: Any) -> Path:
        """Persist a Python object (model, scaler, pipeline) via joblib."""
        out = self.path(key)
        joblib.dump(obj, out)
        logger.info("Saved artifact '%s' -> %s", key, out.name)
        return out

    def load(self, key: str) -> Any:
        """Load a joblib artifact.

        Raises:
            FileNotFoundError: If the artifact is missing.
        """
        path = self.path(key)
        if not path.exists():
            raise FileNotFoundError(f"Artifact '{key}' not found at {path}.")
        return joblib.load(path)

    def try_load(self, key: str) -> Optional[Any]:
        """Load an artifact or return ``None`` if it does not exist."""
        return self.load(key) if self.exists(key) else None

    # -- metadata ---------------------------------------------------------- #
    def write_metadata(self, payload: Dict[str, Any]) -> Path:
        """Write the metadata document, stamping version and UTC timestamp."""
        payload = {
            "model_version": CONFIG.model_version,
            "created_utc": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "random_seed": CONFIG.random_seed,
            **payload,
        }
        return save_json(payload, self.path("metadata"))

    def read_metadata(self) -> Dict[str, Any]:
        """Read the metadata document, or return an empty dict if absent."""
        try:
            return load_json(self.path("metadata"))
        except FileNotFoundError:
            return {}

    def summary(self) -> Dict[str, bool]:
        """Return a presence map of every known artifact (for health checks)."""
        return {key: self.exists(key) for key in ARTIFACTS}


def save_feature_metadata(names_by_model: Dict[str, List[str]]) -> Dict[str, Any]:
    """Build a serialisable feature-name manifest for the metadata document."""
    return {"feature_names": names_by_model}


__all__ = ["ARTIFACTS", "ModelRegistry", "save_feature_metadata"]
