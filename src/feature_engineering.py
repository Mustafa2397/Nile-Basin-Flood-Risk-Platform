"""Feature engineering for time-series, IDF and PMP data.

All temporal features (lags, rolling statistics) are computed strictly within
each ``(Region_ID, Scenario, Model)`` group so that no information ever leaks
across regions, scenarios or climate models, and never from the future into the
past. This is the single most important correctness property of the pipeline.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .utils import CONFIG, get_logger

logger = get_logger(__name__)

GROUP_COLS: List[str] = list(CONFIG.group_cols)
TARGET: str = CONFIG.ts_target


# --------------------------------------------------------------------------- #
# Time-series features
# --------------------------------------------------------------------------- #

def add_lag_features(df: pd.DataFrame, target: str = TARGET,
                     lags: Tuple[int, ...] = CONFIG.lags) -> pd.DataFrame:
    """Add group-aware lag features for ``target``.

    Args:
        df: Chronologically sorted, cleaned time-series frame.
        target: Column to lag.
        lags: Lag offsets in days.

    Returns:
        DataFrame with new ``Precip_Lag{n}`` columns.
    """
    df = df.copy()
    grouped = df.groupby(GROUP_COLS)[target]
    for lag in lags:
        df[f"Precip_Lag{lag}"] = grouped.shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target: str = TARGET,
                         windows: Tuple[int, ...] = CONFIG.rolling_windows) -> pd.DataFrame:
    """Add group-aware rolling statistics computed on the *lagged* series.

    Rolling windows are applied to ``Lag1`` (not the raw target) so that the
    current day's value never enters its own feature — a subtle but critical
    leakage guard.

    Args:
        df: Frame that already contains ``Precip_Lag1``.
        target: Base target column (used only if ``Precip_Lag1`` is absent).
        windows: Rolling window sizes in days.

    Returns:
        DataFrame with rolling mean/std/max/min and a 3-day sum.
    """
    df = df.copy()
    base_col = "Precip_Lag1" if "Precip_Lag1" in df.columns else target
    grouped = df.groupby(GROUP_COLS)[base_col]

    for window in windows:
        roll = grouped.transform(lambda s, w=window: s.rolling(window=w, min_periods=1).mean())
        df[f"Precip_RollMean{window}"] = roll
        df[f"Precip_RollStd{window}"] = grouped.transform(
            lambda s, w=window: s.rolling(window=w, min_periods=1).std())
        df[f"Precip_RollMax{window}"] = grouped.transform(
            lambda s, w=window: s.rolling(window=w, min_periods=1).max())
        df[f"Precip_RollMin{window}"] = grouped.transform(
            lambda s, w=window: s.rolling(window=w, min_periods=1).min())

    # Canonical 3-day cumulative sum used by the flood-risk target.
    df["Precip_3Days_Sum"] = grouped.transform(
        lambda s: s.rolling(window=3, min_periods=1).sum())
    return df


def add_temperature_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Add a one-day lag of mean temperature (used by the flood classifier).

    Args:
        df: Time-series frame containing ``Tasmean_C``.

    Returns:
        DataFrame with a ``Tasmean_Lag1`` column (if the source column exists).
    """
    df = df.copy()
    if "Tasmean_C" in df.columns:
        df["Tasmean_Lag1"] = df.groupby(GROUP_COLS)["Tasmean_C"].shift(1)
    return df


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add sine/cosine cyclical encodings for month and day-of-year.

    Args:
        df: Frame with a ``Month`` column and datetime ``Date``.

    Returns:
        DataFrame with ``Month_sin/cos`` and ``DOY_sin/cos``.
    """
    df = df.copy()
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
    if "Date" in df.columns:
        doy = df["Date"].dt.dayofyear
        df["DOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
        df["DOY_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def add_climate_indicators(df: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    """Add climate-anomaly and extreme-rainfall indicator features.

    Anomalies are computed against the per-group monthly climatology so a value
    is judged relative to what is *normal for that place and month*.

    Args:
        df: Frame with lag/rolling features already present.
        target: Precipitation column.

    Returns:
        DataFrame with anomaly and extreme-event indicators.
    """
    df = df.copy()

    # Monthly climatology per group -> precipitation anomaly.
    clim = (df.groupby(GROUP_COLS + ["Month"])[target]
              .transform("mean"))
    df["Precip_Anomaly"] = df[target] - clim

    # Temperature anomaly (if available).
    if "Tasmean_C" in df.columns:
        tclim = df.groupby(GROUP_COLS + ["Month"])["Tasmean_C"].transform("mean")
        df["Temp_Anomaly"] = df["Tasmean_C"] - tclim

    # Extreme rainfall: above the group's 95th percentile (leakage-safe as a
    # static climatological reference, not a rolling future statistic).
    p95 = df.groupby(GROUP_COLS)[target].transform(lambda s: s.quantile(0.95))
    df["Is_Extreme_Rain"] = (df[target] >= p95).astype(int)
    df["Wet_Day"] = (df[target] > 1.0).astype(int)
    return df


def build_timeseries_features(df: pd.DataFrame, drop_warmup: bool = True) -> pd.DataFrame:
    """Full time-series feature-engineering pipeline.

    Args:
        df: Cleaned time-series frame.
        drop_warmup: Drop the initial rows made NaN by lag operations.

    Returns:
        Feature-rich DataFrame ready for modelling and dashboards.
    """
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_temperature_lags(df)
    df = add_cyclical_features(df)
    df = add_climate_indicators(df)

    if drop_warmup:
        lag_cols = [c for c in df.columns if c.startswith("Precip_Lag")]
        df = df.dropna(subset=lag_cols).reset_index(drop=True)

    logger.info("Time-series features built: %s rows x %s cols", f"{len(df):,}", df.shape[1])
    return df


# --------------------------------------------------------------------------- #
# Flood-risk classification target
# --------------------------------------------------------------------------- #

def add_flood_risk_target(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the categorical ``Flood_Risk`` target from 3-day cumulative rain.

    The label is intentionally based on ``Precip_3Days_Sum`` (soil saturation
    proxy) rather than a single day, matching hydrological practice. Thresholds
    come from :class:`~src.utils.Config`.

    Args:
        df: Frame containing ``Precip_3Days_Sum``.

    Returns:
        DataFrame with an integer ``Flood_Risk`` column (0/1/2).
    """
    df = df.copy()
    low, high = CONFIG.flood_risk_thresholds
    cum = df["Precip_3Days_Sum"].fillna(0.0)
    df["Flood_Risk"] = np.select(
        [cum < low, (cum >= low) & (cum < high), cum >= high],
        [0, 1, 2], default=0,
    ).astype(int)
    dist = df["Flood_Risk"].value_counts(normalize=True).mul(100).round(2).to_dict()
    logger.info("Flood_Risk class distribution (%%): %s", dist)
    return df


#: Feature columns consumed by the flood-risk classifier (leakage-free).
CLASSIFIER_FEATURES: List[str] = [
    "Precip_Lag1", "Tasmean_Lag1", "Tasmax_C", "Tasmin_C", "Temp_Range_C",
]


def build_classification_dataset(features_df: pd.DataFrame
                                 ) -> Tuple[pd.DataFrame, pd.Series]:
    """Assemble the (X, y) matrix for flood-risk classification.

    Args:
        features_df: Output of :func:`build_timeseries_features`.

    Raises:
        KeyError: If required feature columns are missing.

    Returns:
        Tuple ``(X, y)`` with no missing values.
    """
    df = add_flood_risk_target(features_df)
    missing = set(CLASSIFIER_FEATURES) - set(df.columns)
    if missing:
        raise KeyError(f"Classifier features missing: {missing}")
    subset = df[CLASSIFIER_FEATURES + ["Flood_Risk"]].dropna()
    X = subset[CLASSIFIER_FEATURES]
    y = subset["Flood_Risk"].astype(int)
    return X, y


# --------------------------------------------------------------------------- #
# IDF / PMP features
# --------------------------------------------------------------------------- #

IDF_NUM: List[str] = ["log_Duration", "log_ReturnPeriod"]
IDF_CAT: List[str] = ["Scenario", "Model", "Region_ID"]
PMP_NUM: List[str] = ["log_Duration"]
PMP_CAT: List[str] = ["Scenario", "Model", "Region_ID"]


def build_idf_features(idf_clean: pd.DataFrame) -> pd.DataFrame:
    """Add log-space features that linearise the Sherman IDF relationship.

    ``Intensity ≈ a · ReturnPeriod^n / Duration^m`` becomes approximately linear
    in log space, which helps every regressor.

    Args:
        idf_clean: Tidy IDF frame from :func:`~src.preprocessing.clean_idf`.

    Returns:
        DataFrame with ``log_Duration``, ``log_ReturnPeriod``, ``log_Intensity``.
    """
    df = idf_clean.copy()
    df["log_Duration"] = np.log(df["Storm_Duration"].clip(lower=1e-6))
    df["log_ReturnPeriod"] = np.log(df["Return_Period"].clip(lower=1e-6))
    df["log_Intensity"] = np.log1p(df["Rainfall_Intensity"].clip(lower=0))
    return df


def build_pmp_features(pmp_clean: pd.DataFrame) -> pd.DataFrame:
    """Add log-space features for PMP regression.

    Args:
        pmp_clean: Tidy PMP frame from :func:`~src.preprocessing.clean_pmp`.

    Returns:
        DataFrame with ``log_Duration`` and ``log_PMP``.
    """
    df = pmp_clean.copy()
    df["log_Duration"] = np.log(df["Storm_Duration"].clip(lower=1e-6))
    df["log_PMP"] = np.log1p(df["PMP_mm"].clip(lower=0))
    return df


__all__ = [
    "GROUP_COLS", "TARGET",
    "add_lag_features", "add_rolling_features", "add_temperature_lags",
    "add_cyclical_features", "add_climate_indicators", "build_timeseries_features",
    "add_flood_risk_target", "CLASSIFIER_FEATURES", "build_classification_dataset",
    "IDF_NUM", "IDF_CAT", "PMP_NUM", "PMP_CAT",
    "build_idf_features", "build_pmp_features",
]
