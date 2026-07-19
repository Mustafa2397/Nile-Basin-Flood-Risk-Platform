"""Data loading, cleaning and validation for all three raw datasets.

Consolidates the cleaning logic that was previously spread across
``Flood_Calculator_Regression_Model4.ipynb`` (IDF/PMP) and
``Idea2-Climate-Time-Machine.ipynb`` (time series) into a single, reusable and
well-validated module.

The raw files have two structural quirks handled here:

* ``Master_IDF_Data.csv`` — the real return-period/intensity matrix is squashed
  into the ``Duration_min`` text column as semicolon-separated values, with a
  buried "header" row per group. ``Frequency_yr`` / ``Intensity_mm`` are empty.
* ``Master_PMP_Data.csv`` — duration and PMP are concatenated into one
  ``"Duration [min];PMP [mm]"`` column.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .utils import CONFIG, get_logger

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when a dataset fails an integrity check."""


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV with a clear error if the path is missing.

    Args:
        path: CSV file path.
        **kwargs: Forwarded to :func:`pandas.read_csv`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.

    Returns:
        The loaded DataFrame.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Expected data file not found: {path}. "
            "Ensure the CSV is present under data/ (large files use Git LFS)."
        )
    logger.info("Loading %s", path.name)
    return pd.read_csv(path, **kwargs)


def load_raw_idf(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw IDF CSV."""
    return _read_csv(path or CONFIG.paths.raw_idf)


def load_raw_pmp(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw PMP CSV."""
    return _read_csv(path or CONFIG.paths.raw_pmp)


def load_raw_timeseries(path: Optional[Path] = None,
                        nrows: Optional[int] = None) -> pd.DataFrame:
    """Load the raw time-series CSV.

    Args:
        path: Optional override path.
        nrows: Optionally cap the number of rows (handy for smoke tests).

    Returns:
        The loaded DataFrame with ``Date`` parsed to datetime.
    """
    df = _read_csv(path or CONFIG.paths.raw_timeseries, nrows=nrows)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


# --------------------------------------------------------------------------- #
# Cleaning — IDF
# --------------------------------------------------------------------------- #

def clean_idf(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Decode the squashed IDF matrix into a tidy long-format table.

    Each group ``(Region_ID, Scenario, Period, Model)`` contains a buried
    header row (return periods) followed by one row per storm duration. This
    routine reconstructs the (duration, return-period, intensity) triples.

    Args:
        raw_df: Raw IDF DataFrame as loaded from disk.

    Raises:
        DataValidationError: If the expected columns are missing.

    Returns:
        Tidy DataFrame with columns ``Region_ID, Scenario, Period, Model,
        Storm_Duration, Return_Period, Rainfall_Intensity``.
    """
    required = {"Region_ID", "Duration_min", "Scenario", "Period", "Model"}
    missing = required - set(raw_df.columns)
    if missing:
        raise DataValidationError(f"IDF raw data missing columns: {missing}")

    df = raw_df[["Region_ID", "Duration_min", "Scenario", "Period", "Model"]].drop_duplicates()

    records: List[tuple] = []
    group_cols = ["Region_ID", "Scenario", "Period", "Model"]
    for (region, scenario, period, model), group in df.groupby(group_cols):
        rows = [str(r).split(";") for r in group["Duration_min"]]
        if not rows:
            continue
        try:
            # First row is the header: element 0 is a placeholder (0.0),
            # the rest are the true return periods.
            return_periods = [float(v) for v in rows[0][1:]]
        except (ValueError, IndexError):
            logger.warning("Skipping malformed IDF group %s", (region, scenario, period, model))
            continue
        for row in rows[1:]:
            try:
                values = [float(v) for v in row]
            except ValueError:
                continue
            duration, intensities = values[0], values[1:]
            for rp, intensity in zip(return_periods, intensities):
                records.append((region, scenario, period, model, duration, rp, intensity))

    clean = pd.DataFrame(records, columns=[
        "Region_ID", "Scenario", "Period", "Model",
        "Storm_Duration", "Return_Period", "Rainfall_Intensity",
    ])
    clean = clean.drop_duplicates().reset_index(drop=True)
    logger.info("Cleaned IDF: %s rows", f"{len(clean):,}")
    return clean


# --------------------------------------------------------------------------- #
# Cleaning — PMP
# --------------------------------------------------------------------------- #

def clean_pmp(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Split the concatenated duration/PMP column into a tidy table.

    Args:
        raw_df: Raw PMP DataFrame.

    Raises:
        DataValidationError: If no duration column can be located.

    Returns:
        Tidy DataFrame with ``Region_ID, Scenario, Period, Model,
        Storm_Duration, PMP_mm``.
    """
    df = raw_df.copy()
    split_candidates = [c for c in df.columns if "Duration" in c]
    if not split_candidates:
        raise DataValidationError("PMP raw data has no 'Duration' column to split.")
    split_col = split_candidates[0]

    parts = df[split_col].astype(str).str.split(";", expand=True)
    df["Storm_Duration"] = pd.to_numeric(parts[0], errors="coerce")
    df["PMP_mm"] = pd.to_numeric(parts[1], errors="coerce")

    clean = (
        df[["Region_ID", "Scenario", "Period", "Model", "Storm_Duration", "PMP_mm"]]
        .dropna(subset=["Storm_Duration", "PMP_mm"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    logger.info("Cleaned PMP: %s rows", f"{len(clean):,}")
    return clean


# --------------------------------------------------------------------------- #
# Cleaning — Time series
# --------------------------------------------------------------------------- #

def clean_timeseries(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and chronologically order the daily climate time series.

    Steps (merged from the original notebooks):
        1. Parse ``Date`` safely, dropping unparseable rows.
        2. Sort by ``Region_ID -> Scenario -> Model -> Date``.
        3. Remove duplicate ``(Region_ID, Scenario, Model, Date)`` records.
        4. Fill missing precipitation with 0 (no-rain assumption).
        5. Impute remaining climate variables within each group (ffill/bfill).
        6. Re-derive ``Year`` / ``Month`` from ``Date`` for consistency.

    Args:
        raw_df: Raw time-series DataFrame (``Date`` may be str or datetime).

    Returns:
        A cleaned, chronologically consistent DataFrame.
    """
    df = raw_df.copy()

    if not np.issubdtype(df["Date"].dtype, np.datetime64):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    before = len(df)
    df = df[df["Date"].notna()]
    if len(df) < before:
        logger.warning("Dropped %s rows with unparseable dates", before - len(df))

    df = df.sort_values(by=["Region_ID", "Scenario", "Model", "Date"]).reset_index(drop=True)
    df = df.drop_duplicates(subset=["Region_ID", "Scenario", "Model", "Date"])

    df["Precipitation_mm"] = df["Precipitation_mm"].fillna(0.0)

    climate_cols = [c for c in ["Tasmax_C", "Tasmin_C", "Tasmean_C", "Temp_Range_C"]
                    if c in df.columns]
    if climate_cols:
        group_cols = list(CONFIG.group_cols)
        df[climate_cols] = (
            df.groupby(group_cols)[climate_cols]
            .transform(lambda s: s.ffill().bfill())
        )
        df[climate_cols] = df[climate_cols].fillna(df[climate_cols].median())

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month

    logger.info("Cleaned time series: %s rows", f"{len(df):,}")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def validate_dataframe(df: pd.DataFrame, name: str,
                       non_negative: Optional[List[str]] = None,
                       required: Optional[List[str]] = None) -> pd.DataFrame:
    """Run a suite of integrity checks and log a concise report.

    Args:
        df: DataFrame to validate.
        name: Human name used in log messages.
        non_negative: Columns that must not contain negative values.
        required: Columns that must be present.

    Raises:
        DataValidationError: If the DataFrame is empty, a required column is
            missing, or a non-negative column contains negatives.

    Returns:
        The same DataFrame (enables fluent chaining).
    """
    if df.empty:
        raise DataValidationError(f"[{name}] DataFrame is empty after cleaning.")

    if required:
        missing = set(required) - set(df.columns)
        if missing:
            raise DataValidationError(f"[{name}] missing required columns: {missing}")

    n_dupes = int(df.duplicated().sum())
    n_nulls = int(df.isna().sum().sum())
    logger.info("[%s] rows=%s | duplicate rows=%s | total nulls=%s",
                name, f"{len(df):,}", n_dupes, n_nulls)

    if non_negative:
        for col in non_negative:
            if col in df.columns:
                n_neg = int((df[col] < 0).sum())
                if n_neg:
                    raise DataValidationError(
                        f"[{name}] column '{col}' has {n_neg} negative values."
                    )
    return df


def clean_all(nrows: Optional[int] = None) -> dict:
    """Convenience one-shot that loads and cleans every dataset.

    Args:
        nrows: Optional cap on time-series rows for fast experimentation.

    Returns:
        Dict with keys ``idf``, ``pmp`` and ``timeseries`` holding clean frames.
    """
    idf = validate_dataframe(
        clean_idf(load_raw_idf()), "IDF",
        non_negative=["Storm_Duration", "Return_Period", "Rainfall_Intensity"],
        required=["Storm_Duration", "Return_Period", "Rainfall_Intensity"],
    )
    pmp = validate_dataframe(
        clean_pmp(load_raw_pmp()), "PMP",
        non_negative=["Storm_Duration", "PMP_mm"],
        required=["Storm_Duration", "PMP_mm"],
    )
    ts = validate_dataframe(
        clean_timeseries(load_raw_timeseries(nrows=nrows)), "TimeSeries",
        non_negative=["Precipitation_mm"],
        required=["Date", "Precipitation_mm", "Region_ID", "Scenario", "Model"],
    )
    return {"idf": idf, "pmp": pmp, "timeseries": ts}


__all__ = [
    "DataValidationError", "load_raw_idf", "load_raw_pmp", "load_raw_timeseries",
    "clean_idf", "clean_pmp", "clean_timeseries", "validate_dataframe", "clean_all",
]
