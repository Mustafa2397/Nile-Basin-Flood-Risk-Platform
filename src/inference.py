"""Unified inference pipeline: raw user input -> flood risk + recommendations.

Loads the persisted artifacts once and exposes high-level, UI-friendly
prediction methods. The flow for every prediction is:

    raw input -> feature construction -> scaling -> model -> risk -> advice

so the Gradio layer never has to know how features are built or scaled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .deployment import ModelRegistry
from .utils import CONFIG, get_logger, region_label

logger = get_logger(__name__)

#: Feature order expected by the flood-risk classifier (must match training).
CLASSIFIER_FEATURES: List[str] = [
    "Precip_Lag1", "Tasmean_Lag1", "Tasmax_C", "Tasmin_C", "Temp_Range_C",
]

#: Action guidance keyed by risk label.
RECOMMENDATIONS: Dict[str, List[str]] = {
    "Low": [
        "Maintain routine monitoring of rainfall gauges.",
        "No special drainage action required.",
        "Continue standard seasonal preparedness.",
    ],
    "Moderate": [
        "Issue an advisory to local authorities and clear primary drainage channels.",
        "Pre-position pumps and sandbags in low-lying districts.",
        "Increase gauge-reading frequency to twice daily.",
    ],
    "High": [
        "Activate the emergency flood-response plan immediately.",
        "Alert downstream communities and prepare evacuation routes.",
        "Deploy pumping capacity and inspect embankments/dams for overtopping.",
        "Coordinate with meteorological services for hourly updates.",
    ],
}


@dataclass
class FloodPrediction:
    """Structured result returned by the flood-risk methods."""

    risk_label: str
    risk_index: int
    probability: float                      # probability of the predicted class
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0                 # max class probability
    recommendations: List[str] = field(default_factory=list)


@dataclass
class FloodDayForecast:
    """Structured result of a multi-day, walk-forward flood-day scan.

    Attributes:
        horizon_days: Number of future days scanned.
        first_high_risk_day: 1-based day offset of the first predicted
            High-risk day, or ``None`` if the horizon never reaches High.
        first_high_risk_date: Calendar date of ``first_high_risk_day``.
        peak_day: 1-based day offset of the single worst day in the horizon.
        peak_date: Calendar date of ``peak_day``.
        peak_trailing_sum_mm: Trailing 3-day rainfall (mm) on ``peak_day``.
        series: Full day-by-day forecast — ``Date``, ``Predicted_Precip_mm``,
            ``Precip_3Day_Trailing_Sum`` and ``Risk_Label`` columns.
    """

    horizon_days: int
    first_high_risk_day: Optional[int]
    first_high_risk_date: Optional[pd.Timestamp]
    peak_day: int
    peak_date: pd.Timestamp
    peak_trailing_sum_mm: float
    series: pd.DataFrame


class FloodRiskPredictor:
    """High-level inference facade over all trained artifacts.

    Args:
        registry: Optional pre-built :class:`~src.deployment.ModelRegistry`.
    """

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()
        self._idf = self.registry.try_load("idf_regressor")
        self._pmp = self.registry.try_load("pmp_regressor")
        self._clf = self.registry.try_load("flood_classifier")
        self._scaler = self.registry.try_load("flood_scaler")
        self._fc_pre = self.registry.try_load("forecast_preprocessor")
        self._fc_xgb = self.registry.try_load("forecast_xgb")
        self.metadata = self.registry.read_metadata()
        self._climatology = self.metadata.get("region_climatology", {})

    # -- health ------------------------------------------------------------ #
    @property
    def ready(self) -> bool:
        """Whether the essential artifacts are loaded."""
        return all(x is not None for x in (self._idf, self._pmp, self._clf, self._scaler))

    def forecast_service(self):
        """Return a :class:`~src.forecasting.ForecastService` if available."""
        if self._fc_pre is None or self._fc_xgb is None:
            return None
        from .forecasting import ForecastService
        return ForecastService(self._fc_pre, self._fc_xgb)

    # -- IDF / PMP regression --------------------------------------------- #
    def predict_idf_intensity(self, region: int, scenario: str, model: str,
                              duration: float, return_period: float) -> float:
        """Predict rainfall intensity (mm) from the IDF regressor.

        Raises:
            RuntimeError: If the IDF model is not loaded.
        """
        if self._idf is None:
            raise RuntimeError("IDF model artifact is not available.")
        row = pd.DataFrame([{
            "log_Duration": np.log(max(duration, 1e-6)),
            "log_ReturnPeriod": np.log(max(return_period, 1e-6)),
            "Scenario": scenario, "Model": model, "Region_ID": region,
        }])
        return float(np.expm1(self._idf.predict(row)[0]))

    def predict_pmp(self, region: int, scenario: str, model: str,
                    duration: float) -> float:
        """Predict Probable Maximum Precipitation (mm).

        Raises:
            RuntimeError: If the PMP model is not loaded.
        """
        if self._pmp is None:
            raise RuntimeError("PMP model artifact is not available.")
        row = pd.DataFrame([{
            "log_Duration": np.log(max(duration, 1e-6)),
            "Scenario": scenario, "Model": model, "Region_ID": region,
        }])
        return float(np.expm1(self._pmp.predict(row)[0]))

    # -- Flood-risk classification ---------------------------------------- #
    def _climate_defaults(self, region: int) -> Dict[str, float]:
        """Return climatological temperature defaults for a region."""
        default = {"Tasmax_C": 30.0, "Tasmin_C": 18.0, "Tasmean_C": 24.0,
                   "Temp_Range_C": 12.0}
        return self._climatology.get(str(region), self._climatology.get(region, default))

    def predict_flood_risk(self, precip_lag1: float, tasmean_lag1: float,
                           tasmax: float, tasmin: float,
                           temp_range: float) -> FloodPrediction:
        """Classify flood risk from leakage-safe climate features.

        Raises:
            RuntimeError: If classifier/scaler are not loaded.
        """
        if self._clf is None or self._scaler is None:
            raise RuntimeError("Flood classifier artifacts are not available.")
        row = pd.DataFrame([[precip_lag1, tasmean_lag1, tasmax, tasmin, temp_range]],
                           columns=CLASSIFIER_FEATURES)
        scaled = self._scaler.transform(row)
        proba = self._clf.predict_proba(scaled)[0]
        idx = int(np.argmax(proba))
        labels = list(CONFIG.flood_risk_labels)
        label = labels[idx] if idx < len(labels) else str(idx)
        return FloodPrediction(
            risk_label=label, risk_index=idx, probability=round(float(proba[idx]), 4),
            class_probabilities={labels[i]: round(float(p), 4) for i, p in enumerate(proba)},
            confidence=round(float(np.max(proba)), 4),
            recommendations=RECOMMENDATIONS.get(label, []),
        )

    def flood_calculator(self, region: int, storm_duration: float,
                         return_period: float, rainfall_mm: float) -> FloodPrediction:
        """End-to-end flood calculator for the interactive tab.

        Bridges hydrological inputs (duration, return period, rainfall) to the
        climate-feature classifier using region climatological defaults, so the
        prediction is genuinely model-driven rather than a lookup.

        Args:
            region: Region id.
            storm_duration: Storm duration in minutes (contextual).
            return_period: Return period in years (contextual).
            rainfall_mm: Observed/expected rainfall (mm) — used as the lag-1
                precipitation proxy that drives near-term flood risk.

        Returns:
            A :class:`FloodPrediction`.
        """
        clim = self._climate_defaults(region)
        prediction = self.predict_flood_risk(
            precip_lag1=rainfall_mm,
            tasmean_lag1=clim["Tasmean_C"],
            tasmax=clim["Tasmax_C"], tasmin=clim["Tasmin_C"],
            temp_range=clim["Temp_Range_C"],
        )
        logger.debug("Flood calc region=%s rain=%.1f -> %s",
                     region_label(region), rainfall_mm, prediction.risk_label)
        return prediction

    # -- Multi-day flood-day outlook ---------------------------------------- #
    def predict_flood_day(self, history_df: pd.DataFrame, region: int,
                          horizon_days: int = 30) -> FloodDayForecast:
        """Walk the day-ahead forecaster forward to estimate a flood day.

        Chains :meth:`~src.forecasting.ForecastService.forecast_horizon`
        forward, then classifies each forecast day with the *same* trailing
        3-day cumulative-rainfall thresholds (``CONFIG.flood_risk_thresholds``)
        used to label ``Flood_Risk`` at training time — so this stays
        consistent with the trained classifier's own hydrological definition
        rather than introducing a second, differently-calibrated rule.

        Args:
            history_df: Feature-engineered, date-sorted rows for a single
                (Region, Scenario, Model) group, with at least 3 trailing
                days of precipitation history.
            region: Region id (used to look up climatological temperature
                defaults for the future days).
            horizon_days: Number of future days to scan.

        Returns:
            A :class:`FloodDayForecast`.

        Raises:
            RuntimeError: If forecast artifacts or sufficient history are
                unavailable.
        """
        service = self.forecast_service()
        if service is None:
            raise RuntimeError("Forecast artifacts are not available.")
        if history_df is None or len(history_df) < 3:
            raise RuntimeError(
                "Not enough recent history for this region/scenario/model to forecast.")

        clim = self._climate_defaults(region)
        series = service.forecast_horizon(history_df, clim, horizon_days=horizon_days)

        low, high = CONFIG.flood_risk_thresholds
        labels = list(CONFIG.flood_risk_labels)
        series = series.reset_index(drop=True)
        series["Risk_Label"] = np.select(
            [series["Precip_3Day_Trailing_Sum"] < low,
             series["Precip_3Day_Trailing_Sum"] < high],
            [labels[0], labels[1]], default=labels[2],
        )

        high_days = series[series["Risk_Label"] == labels[2]]
        peak_idx = int(series["Precip_3Day_Trailing_Sum"].idxmax())

        return FloodDayForecast(
            horizon_days=horizon_days,
            first_high_risk_day=int(high_days.index[0]) + 1 if not high_days.empty else None,
            first_high_risk_date=high_days["Date"].iloc[0] if not high_days.empty else None,
            peak_day=peak_idx + 1,
            peak_date=series.loc[peak_idx, "Date"],
            peak_trailing_sum_mm=float(series.loc[peak_idx, "Precip_3Day_Trailing_Sum"]),
            series=series,
        )


#: Process-wide singleton so artifacts load only once.
_PREDICTOR: Optional[FloodRiskPredictor] = None


def get_predictor() -> FloodRiskPredictor:
    """Return the shared :class:`FloodRiskPredictor`, creating it on first use."""
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = FloodRiskPredictor()
    return _PREDICTOR


__all__ = [
    "CLASSIFIER_FEATURES", "RECOMMENDATIONS", "FloodPrediction", "FloodDayForecast",
    "FloodRiskPredictor", "get_predictor",
]
