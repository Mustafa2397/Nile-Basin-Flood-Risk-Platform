"""Core utilities: configuration, logging, reproducibility and IO helpers.

This module centralises every cross-cutting concern used across the
Nile Basin Flood Risk Prediction platform so that the rest of the code base
stays free of hard-coded paths, magic constants and duplicated boilerplate.

Nothing in here has side effects at import time except the creation of the
project directory tree, which is idempotent and safe.
"""
from __future__ import annotations

import json
import logging
import os
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

# --------------------------------------------------------------------------- #
# Paths & configuration
# --------------------------------------------------------------------------- #

#: Absolute path to the project root (the directory that contains ``app.py``).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    """Canonical, environment-independent project paths.

    Every path is derived from :data:`PROJECT_ROOT` so the project can be
    cloned or deployed anywhere (local machine, CI, Hugging Face Spaces)
    without a single hard-coded absolute path.
    """

    root: Path = PROJECT_ROOT
    data: Path = PROJECT_ROOT / "data"
    models: Path = PROJECT_ROOT / "models"
    outputs: Path = PROJECT_ROOT / "outputs"
    figures: Path = PROJECT_ROOT / "figures"
    dashboard: Path = PROJECT_ROOT / "dashboard"
    assets: Path = PROJECT_ROOT / "assets"

    # Raw data files ------------------------------------------------------- #
    raw_timeseries: Path = PROJECT_ROOT / "data" / "Master_TimeSeries_Data.csv"
    raw_idf: Path = PROJECT_ROOT / "data" / "Master_IDF_Data.csv"
    raw_pmp: Path = PROJECT_ROOT / "data" / "Master_PMP_Data.csv"

    def ensure(self) -> None:
        """Create every writable directory if it does not already exist."""
        for directory in (self.data, self.models, self.outputs,
                           self.figures, self.dashboard, self.assets):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Config:
    """Immutable global configuration for the whole platform.

    Grouped by concern so that a reader can reason about one area at a time.
    Values were reverse-engineered from the original research notebooks and
    tuned for a CPU-only deployment target.
    """

    # Reproducibility ------------------------------------------------------ #
    random_seed: int = 42

    # Grouping keys that keep independent climate timelines separated. Lag and
    # rolling features are ALWAYS computed within these groups to avoid leakage.
    group_cols: tuple = ("Region_ID", "Scenario", "Model")
    ts_target: str = "Precipitation_mm"

    # Feature engineering -------------------------------------------------- #
    lags: tuple = (1, 2, 3)
    rolling_windows: tuple = (3, 7, 30)
    precip_clip_max: float = 100.0  # mm/day, guards against corrupt spikes

    # Flood-risk classification thresholds on the 3-day cumulative rainfall.
    # 0 = Low, 1 = Moderate, 2 = High. Derived from hydrological guidance and
    # the ~90/7/2 class balance reported in the original notebook.
    flood_risk_thresholds: tuple = (20.0, 50.0)  # mm over 3 days
    flood_risk_labels: tuple = ("Low", "Moderate", "High")

    # Modelling ------------------------------------------------------------ #
    test_size: float = 0.2
    cv_folds: int = 3
    ts_cutoff_date: str = "2055-01-01"  # chronological split point
    n_jobs: int = 1  # 1 keeps Windows / Spaces workers stable

    # Deep learning -------------------------------------------------------- #
    sequence_length: int = 30
    lstm_hidden_size: int = 64
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.2
    lstm_bidirectional: bool = True
    lstm_max_epochs: int = 5   # small by design; ship a checkpoint, not a GPU job
    lstm_batch_size: int = 256
    lstm_lr: float = 1e-3

    # Versioning ----------------------------------------------------------- #
    model_version: str = "1.0.0"

    paths: Paths = field(default_factory=Paths)


#: Singleton configuration object imported across the code base.
CONFIG = Config()
CONFIG.paths.ensure()


#: Human-readable names for the Nile-Basin region identifiers used in the demo.
REGION_NAMES: Dict[int, str] = {
    1355: "Musoma, Tanzania",
    83: "Luxor, Egypt",
    99: "Aswan, Egypt",
    1300: "Mwanza, Tanzania",
    703: "Bahir Dar, Ethiopia",
    915: "Addis Ababa, Ethiopia",
}


def region_label(region_id: int) -> str:
    """Return a human-friendly label for a region id, falling back to the id."""
    return REGION_NAMES.get(int(region_id), str(region_id))


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_configured = False


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once, idempotently.

    Args:
        level: Logging level (defaults to ``logging.INFO``).
    """
    global _configured
    if _configured:
        return
    logging.basicConfig(level=level, format=_LOG_FORMAT, datefmt="%H:%M:%S")
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger, ensuring logging is configured.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A configured :class:`logging.Logger`.
    """
    setup_logging()
    return logging.getLogger(name)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #

def set_seed(seed: Optional[int] = None) -> int:
    """Seed Python, NumPy and (if available) PyTorch RNGs.

    Args:
        seed: Seed value. When ``None`` the configured seed is used.

    Returns:
        The seed that was applied (useful for logging).
    """
    seed = CONFIG.random_seed if seed is None else seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is an optional-at-runtime dependency
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch always present in prod
        pass
    return seed


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #

def save_json(obj: Dict[str, Any], path: Path) -> Path:
    """Serialise a dictionary to pretty JSON, creating parent dirs.

    Args:
        obj: JSON-serialisable mapping.
        path: Destination file path.

    Returns:
        The path written to.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
    return path


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file into a dictionary.

    Args:
        path: Source file path.

    Raises:
        FileNotFoundError: If the file does not exist.

    Returns:
        The parsed dictionary.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@contextmanager
def timer(label: str = "block") -> Iterator[Dict[str, float]]:
    """Context manager that measures wall-clock time of a code block.

    Example:
        >>> with timer("train") as t:
        ...     model.fit(X, y)
        >>> t["elapsed"]

    Args:
        label: Human-readable label used in the debug log line.

    Yields:
        A mutable dict; after the block ``dict['elapsed']`` holds seconds.
    """
    logger = get_logger(__name__)
    holder: Dict[str, float] = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield holder
    finally:
        holder["elapsed"] = time.perf_counter() - start
        logger.debug("[timer] %s took %.3fs", label, holder["elapsed"])


def list_available_columns(required: List[str], available: List[str]) -> List[str]:
    """Return the subset of ``required`` columns present in ``available``.

    A defensive helper used by feature selection so that a missing optional
    column degrades gracefully instead of raising a ``KeyError``.
    """
    present = [c for c in required if c in available]
    missing = set(required) - set(present)
    if missing:
        get_logger(__name__).warning("Columns not found and skipped: %s", missing)
    return present


__all__ = [
    "PROJECT_ROOT", "Paths", "Config", "CONFIG", "REGION_NAMES", "region_label",
    "setup_logging", "get_logger", "set_seed", "save_json", "load_json",
    "timer", "list_available_columns",
]
