"""Unit tests for the core data and modelling components.

These tests are intentionally lightweight and use small synthetic frames so
they run in milliseconds without the full datasets. Run with ``pytest``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (add_flood_risk_target, add_lag_features,
                                     add_rolling_features, build_idf_features)
from src.evaluation import classification_metrics, regression_metrics
from src.forecasting import (ForecastService, _add_forecast_target,
                             train_sequential_xgb_forecaster)
from src.inference import RECOMMENDATIONS
from src.preprocessing import DataValidationError, clean_pmp, validate_dataframe


def _toy_timeseries() -> pd.DataFrame:
    """Two regions x 40 days of synthetic daily data."""
    rows = []
    for region in (1, 2):
        for i in range(40):
            rows.append({
                "Region_ID": region, "Scenario": "rcp4.5", "Model": "M1",
                "Date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
                "Precipitation_mm": float(i % 7), "Month": 1,
            })
    return pd.DataFrame(rows)


def test_lag_features_do_not_leak_across_groups():
    df = add_lag_features(_toy_timeseries())
    # The first row of each region must have a NaN lag (no cross-group leakage).
    firsts = df.groupby("Region_ID").head(1)
    assert firsts["Precip_Lag1"].isna().all()


def test_rolling_uses_lagged_series():
    df = add_rolling_features(add_lag_features(_toy_timeseries()))
    assert "Precip_3Days_Sum" in df.columns
    assert "Precip_RollMean3" in df.columns


def test_flood_risk_target_labels():
    df = add_rolling_features(add_lag_features(_toy_timeseries()))
    df = add_flood_risk_target(df)
    assert set(df["Flood_Risk"].unique()).issubset({0, 1, 2})


def test_idf_log_features_are_finite():
    idf = pd.DataFrame({
        "Region_ID": [1, 1], "Scenario": ["hist", "hist"], "Model": ["M", "M"],
        "Storm_Duration": [5.0, 60.0], "Return_Period": [2.0, 10.0],
        "Rainfall_Intensity": [3.0, 12.0],
    })
    out = build_idf_features(idf)
    assert np.isfinite(out[["log_Duration", "log_ReturnPeriod", "log_Intensity"]]).all().all()


def test_clean_pmp_splits_semicolon_column():
    raw = pd.DataFrame({
        "Region_ID": [1, 1], "Duration [min];PMP [mm]": ["5.0;6.2", "10.0;12.4"],
        "Scenario": ["hist", "hist"], "Period": ["p", "p"], "Model": ["M", "M"],
    })
    out = clean_pmp(raw)
    assert list(out["Storm_Duration"]) == [5.0, 10.0]
    assert out["PMP_mm"].tolist() == [6.2, 12.4]


def test_validate_dataframe_rejects_negatives():
    bad = pd.DataFrame({"x": [1.0, -2.0]})
    with pytest.raises(DataValidationError):
        validate_dataframe(bad, "bad", non_negative=["x"])


def test_regression_metrics_perfect():
    y = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y, y)
    assert m["R2"] == 1.0 and m["MAE"] == 0.0


def test_classification_metrics_keys():
    y = np.array([0, 1, 2, 0])
    m = classification_metrics(y, y)
    assert {"Accuracy", "Precision", "Recall", "F1"} <= set(m)


def test_recommendations_cover_all_labels():
    assert {"Low", "Moderate", "High"} <= set(RECOMMENDATIONS)


def _toy_forecast_frame() -> pd.DataFrame:
    """Two regions x 40 days with every forecast feature pre-populated."""
    rows = []
    for region in (1, 2):
        for i in range(40):
            precip = float(i % 7)
            rows.append({
                "Region_ID": region, "Scenario": "rcp4.5", "Model": "M1",
                "Date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
                "Precipitation_mm": precip,
                "Precip_Lag1": precip, "Precip_Lag2": precip, "Precip_Lag3": precip,
                "Precip_3Days_Sum": precip * 3,
                "Precip_RollMean7": precip, "Precip_RollMean30": precip,
                "Tasmax_C": 30.0, "Tasmin_C": 18.0, "Tasmean_C": 24.0, "Temp_Range_C": 12.0,
                "Month_sin": 0.5, "Month_cos": 0.866,
            })
    return pd.DataFrame(rows)


def test_forecast_target_next_day_no_leak_across_groups():
    df = _add_forecast_target(_toy_forecast_frame())
    # The last row of each group has no "next day" within that same group.
    lasts = df.sort_values("Date").groupby("Region_ID").tail(1)
    assert lasts["Precip_NextDay"].isna().all()


def test_train_sequential_xgb_forecaster_returns_valid_metrics():
    pre, model, metrics = train_sequential_xgb_forecaster(
        _toy_forecast_frame(), max_rows_per_region=100)
    assert {"MAE", "MSE", "RMSE", "R2"} <= set(metrics)
    assert hasattr(model, "predict")
    assert hasattr(pre, "transform")


def test_forecast_horizon_walks_forward_with_expected_shape():
    df = _toy_forecast_frame()
    pre, model, _ = train_sequential_xgb_forecaster(df, max_rows_per_region=100)
    service = ForecastService(pre, model)
    climatology = {"Tasmax_C": 30.0, "Tasmin_C": 18.0, "Tasmean_C": 24.0, "Temp_Range_C": 12.0}
    history = df[df["Region_ID"] == 1]
    out = service.forecast_horizon(history, climatology, horizon_days=5)
    assert len(out) == 5
    assert list(out.columns) == ["Date", "Predicted_Precip_mm", "Precip_3Day_Trailing_Sum"]
    assert out["Date"].is_monotonic_increasing


def test_predict_series_aligns_prediction_to_next_day():
    df = _toy_forecast_frame()
    pre, model, _ = train_sequential_xgb_forecaster(df, max_rows_per_region=100)
    service = ForecastService(pre, model)
    history = df[df["Region_ID"] == 1]
    result = service.predict_series(history)
    assert set(result.columns) == {"Date", "actual", "predicted"}
    # Every row but the last has a known "next day" actual to compare against.
    assert len(result) == len(history) - 1
