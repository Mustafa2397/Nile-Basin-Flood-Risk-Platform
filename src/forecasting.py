"""Time-series forecasting: training and inference.

Two complementary forecasters for daily precipitation:

* **Sequential XGBoost** - a one-day-ahead tabular regressor trained on the
  already-engineered lag/rolling/cyclical features (see
  :mod:`src.feature_engineering`), evaluated on a genuine chronological
  holdout (``CONFIG.ts_cutoff_date``). This representation was chosen over a
  flattened raw sliding window because it is far more sample-efficient for a
  tree model and keeps every group's most recent history summarised in a
  handful of columns instead of ~300 mostly-zero inputs.
* **PyTorch-Lightning LSTM** - a bidirectional LSTM trained per configuration;
  a small checkpoint is shipped and can be re-trained on GPU offline.

All lag/rolling features are built strictly *within* each
``(Region_ID, Scenario, Model)`` group so sequences never span a
discontinuity between two groups' timelines.

Note on target difficulty: daily precipitation in this dataset is
zero-inflated (~73% of days are exactly 0 mm) and weakly autocorrelated
(corr(day *t*, day *t-1*) ~= 0.10), so a modest R2 is the realistic ceiling for
a one-day-ahead model - this is a property of daily climate-model output, not
a fixable modelling gap.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from .evaluation import regression_metrics
from .modeling import build_sequential_xgb
from .utils import CONFIG, get_logger

logger = get_logger(__name__)

#: Numeric features fed to the forecasters (all leakage-safe / past-only).
FORECAST_NUM: List[str] = [
    "Tasmax_C", "Tasmin_C", "Tasmean_C", "Temp_Range_C",
    "Precip_Lag1", "Precip_Lag2", "Precip_Lag3", "Precip_3Days_Sum",
    "Precip_RollMean7", "Precip_RollMean30",
    "Month_sin", "Month_cos",
]

#: Name of the one-day-ahead forecast target column (added at train time).
FORECAST_TARGET: str = "Precip_NextDay"


def _available_features(df: pd.DataFrame) -> List[str]:
    """Return the forecast features actually present in ``df``."""
    return [c for c in FORECAST_NUM if c in df.columns]


def build_forecast_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """Fit a StandardScaler-based preprocessor on the forecast features.

    Args:
        df: Feature-engineered time-series frame.

    Returns:
        A fitted :class:`~sklearn.compose.ColumnTransformer`.
    """
    feats = _available_features(df)
    pre = ColumnTransformer([("num", StandardScaler(), feats)], remainder="drop")
    pre.fit(df[feats])
    return pre


def _prepare_region_matrix(df: pd.DataFrame, pre: ColumnTransformer
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """Transform one region's rows into an aligned (features, target) matrix."""
    feats = _available_features(df)
    ordered = df.sort_values("Date")
    X = pre.transform(ordered[feats])
    y = ordered[CONFIG.ts_target].clip(lower=0, upper=CONFIG.precip_clip_max).to_numpy()
    return np.asarray(X), y


def _add_forecast_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add the one-day-ahead target column, group-aware (no cross-group leak).

    ``Precip_NextDay`` at row *t* equals the raw target at *t + 1* within the
    same ``(Region_ID, Scenario, Model)`` group. This is the *label*, so
    looking one step into the future here is correct supervised-learning
    practice - it is never exposed to the model as an input feature.

    Args:
        df: Feature-engineered, date-sorted time-series frame.

    Returns:
        A copy of ``df`` with a new ``Precip_NextDay`` column.
    """
    df = df.copy()
    df[FORECAST_TARGET] = df.groupby(list(CONFIG.group_cols))[CONFIG.ts_target].shift(-1)
    return df


def train_sequential_xgb_forecaster(
        features_df: pd.DataFrame,
        max_rows_per_region: int = 6000,
) -> Tuple[ColumnTransformer, object, Dict[str, float]]:
    """Train a one-day-ahead precipitation forecaster on tabular features.

    Uses the already-engineered lag/rolling/cyclical columns (fast, dense,
    sample-efficient) and a genuine chronological train/validation split on
    ``CONFIG.ts_cutoff_date``, so the holdout is later-in-time data the model
    never saw - not a different, unrelated (Region, Scenario, Model) group
    mislabelled as "the future" (the bug in the original implementation,
    which concatenated per-region sequence blocks and sliced the last 15% of
    the concatenated array, effectively validating on held-out *regions*
    rather than held-out *time*).

    Args:
        features_df: Output of ``build_timeseries_features``.
        max_rows_per_region: Cap on rows sampled (tail) per group, to keep
            training tractable on CPU while preserving temporal order.

    Returns:
        Tuple ``(preprocessor, fitted_model, validation_metrics)``.

    Raises:
        ValueError: If no valid rows remain after feature/target cleaning.
    """
    df = _add_forecast_target(features_df)
    feats = _available_features(df)
    df = df.dropna(subset=feats + [FORECAST_TARGET])
    if df.empty:
        raise ValueError("No rows with complete features/target for the forecaster.")

    # Cap rows per group (most-recent tail) to keep training tractable. The
    # group columns themselves are not needed downstream (only Date, the
    # engineered features and the target are used), so they are safely
    # excluded from the apply to avoid pandas' grouping-column deprecation.
    df = (df.groupby(list(CONFIG.group_cols), group_keys=False)
            .apply(lambda g: g.sort_values("Date").tail(max_rows_per_region),
                  include_groups=False)
            .reset_index(drop=True))

    cutoff = pd.Timestamp(CONFIG.ts_cutoff_date)
    train_mask = (df["Date"] < cutoff).to_numpy()
    if train_mask.sum() == 0 or (~train_mask).sum() == 0:
        # Small / synthetic frames may not straddle the cutoff (e.g. --fast
        # subsamples): fall back to a temporal 85/15 split on sorted dates.
        order = np.argsort(df["Date"].to_numpy())
        split = int(len(order) * 0.85)
        train_mask = np.zeros(len(df), dtype=bool)
        train_mask[order[:split]] = True

    pre = build_forecast_preprocessor(df.loc[train_mask])
    X_train = pre.transform(df.loc[train_mask, feats])
    X_val = pre.transform(df.loc[~train_mask, feats])
    y_train = df.loc[train_mask, FORECAST_TARGET].clip(
        lower=0, upper=CONFIG.precip_clip_max).to_numpy()
    y_val = df.loc[~train_mask, FORECAST_TARGET].clip(
        lower=0, upper=CONFIG.precip_clip_max).to_numpy()

    model = build_sequential_xgb()
    model.fit(X_train, y_train)
    preds = np.clip(model.predict(X_val), 0, None)
    metrics = regression_metrics(y_val, preds)
    logger.info("Sequential forecaster metrics (chronological holdout, cutoff=%s): %s",
               CONFIG.ts_cutoff_date, metrics)
    return pre, model, metrics


def train_lstm_forecaster(features_df: pd.DataFrame,
                          region: Optional[int] = None,
                          max_epochs: Optional[int] = None) -> Optional[Path]:
    """Train a small LSTM forecaster and save a checkpoint.

    Designed to produce a *shippable artifact* on CPU, not a state-of-the-art
    model. For production accuracy, re-train on GPU with more epochs offline.

    Args:
        features_df: Feature-engineered frame.
        region: Restrict to a single region (defaults to the first).
        max_epochs: Override the configured epoch budget.

    Returns:
        Path to the saved checkpoint, or ``None`` if torch/lightning are absent.
    """
    try:
        import lightning as L
        import torch
        from torch.utils.data import DataLoader

        from .modeling import SequenceDataset, build_lightning_module
    except ImportError:
        logger.warning("PyTorch/Lightning unavailable; skipping LSTM training.")
        return None

    seq_len = CONFIG.sequence_length
    pre = build_forecast_preprocessor(features_df)
    region = region if region is not None else int(features_df["Region_ID"].iloc[0])
    g = features_df[features_df["Region_ID"] == region].sort_values("Date")
    if len(g) <= seq_len + 50:
        logger.warning("Not enough rows for region %s to train LSTM.", region)
        return None

    X, y = _prepare_region_matrix(g, pre)
    split = int(len(X) * 0.85)
    train_ds = SequenceDataset(X[:split], y[:split], seq_len)
    val_ds = SequenceDataset(X[split:], y[split:], seq_len)
    train_loader = DataLoader(train_ds, batch_size=CONFIG.lstm_batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=CONFIG.lstm_batch_size, shuffle=False)

    module = build_lightning_module(input_size=X.shape[1])
    trainer = L.Trainer(
        max_epochs=max_epochs or CONFIG.lstm_max_epochs,
        accelerator="cpu", devices=1, logger=False,
        enable_checkpointing=False, enable_progress_bar=False,
    )
    trainer.fit(module, train_loader, val_loader)

    ckpt_path = CONFIG.paths.models / "lstm_forecaster.ckpt"
    trainer.save_checkpoint(str(ckpt_path))
    logger.info("Saved LSTM checkpoint -> %s", ckpt_path.name)
    return ckpt_path


class ForecastService:
    """Inference wrapper around a fitted preprocessor + one-day-ahead model.

    Args:
        preprocessor: Fitted feature preprocessor (see
            :func:`build_forecast_preprocessor`).
        model: Fitted tabular regressor (sequential XGBoost / HistGB).
    """

    def __init__(self, preprocessor: ColumnTransformer, model: object) -> None:
        self.pre = preprocessor
        self.model = model
        # Read back the exact feature order the preprocessor was fit on, so
        # inference never drifts from what the model actually expects.
        self.feats: List[str] = list(preprocessor.transformers_[0][2])

    def predict_series(self, region_df: pd.DataFrame) -> pd.DataFrame:
        """Predict next-day precipitation across a group's observed history.

        Args:
            region_df: Feature-engineered rows for a single
                (Region, Scenario, Model) group, already filtered.

        Returns:
            DataFrame with ``Date``, ``actual`` and ``predicted`` columns,
            where each row is the forecast for the day *after* the features
            that produced it (empty if there is insufficient history).
        """
        g = region_df.sort_values("Date").reset_index(drop=True)
        next_date = g["Date"].shift(-1)
        next_actual = g[CONFIG.ts_target].shift(-1)
        valid = g[self.feats].notna().all(axis=1) & next_actual.notna() & next_date.notna()
        if not valid.any():
            return pd.DataFrame(columns=["Date", "actual", "predicted"])
        X = self.pre.transform(g.loc[valid, self.feats])
        preds = np.clip(self.model.predict(X), 0, None)
        return pd.DataFrame({
            "Date": next_date[valid].to_numpy(),
            "actual": next_actual[valid].to_numpy(),
            "predicted": preds,
        })

    def forecast_horizon(self, history_df: pd.DataFrame,
                         climatology: Dict[str, float],
                         horizon_days: int = 30) -> pd.DataFrame:
        """Autoregressively forecast daily precipitation beyond known history.

        Each day's prediction is fed back in as the next day's lag/rolling
        features, so the walk can extend past the dataset's last recorded
        date. Future temperature inputs use the region's climatological mean
        (the same fallback :meth:`~src.inference.FloodRiskPredictor` already
        uses) since true future temperatures are not observed.

        Args:
            history_df: Feature-engineered, date-sorted rows for a single
                (Region, Scenario, Model) group. Needs at least 3 trailing
                days of precipitation history.
            climatology: Regional ``Tasmax_C``/``Tasmin_C``/``Tasmean_C``/
                ``Temp_Range_C`` climatological means.
            horizon_days: Number of future days to forecast.

        Returns:
            DataFrame indexed by forecast day with ``Date``,
            ``Predicted_Precip_mm`` and ``Precip_3Day_Trailing_Sum`` (the
            latter uses the identical trailing-window definition as the
            ``Flood_Risk`` training labels, for a consistent risk read-out).
        """
        g = history_df.sort_values("Date").tail(30)
        if len(g) < 3:
            return pd.DataFrame(
                columns=["Date", "Predicted_Precip_mm", "Precip_3Day_Trailing_Sum"])

        # Rolling buffer of observed + predicted precipitation, most-recent last.
        buffer: List[float] = list(np.clip(g[CONFIG.ts_target].to_numpy(), 0, None))
        last_date = g["Date"].iloc[-1]

        rows = []
        for step in range(1, horizon_days + 1):
            next_date = last_date + pd.Timedelta(days=step)
            row = {
                "Precip_Lag1": buffer[-1], "Precip_Lag2": buffer[-2], "Precip_Lag3": buffer[-3],
                "Precip_3Days_Sum": sum(buffer[-3:]),
                "Precip_RollMean7": float(np.mean(buffer[-7:])),
                "Precip_RollMean30": float(np.mean(buffer[-30:])),
                "Tasmax_C": climatology["Tasmax_C"], "Tasmin_C": climatology["Tasmin_C"],
                "Tasmean_C": climatology["Tasmean_C"], "Temp_Range_C": climatology["Temp_Range_C"],
                "Month_sin": np.sin(2 * np.pi * next_date.month / 12.0),
                "Month_cos": np.cos(2 * np.pi * next_date.month / 12.0),
            }
            X = self.pre.transform(pd.DataFrame([row])[self.feats])
            pred = float(np.clip(self.model.predict(X)[0], 0, None))
            buffer.append(pred)
            rows.append({
                "Date": next_date,
                "Predicted_Precip_mm": pred,
                "Precip_3Day_Trailing_Sum": sum(buffer[-3:]),
            })
        return pd.DataFrame(rows)


__all__ = [
    "FORECAST_NUM", "FORECAST_TARGET", "build_forecast_preprocessor",
    "train_sequential_xgb_forecaster", "train_lstm_forecaster", "ForecastService",
]
