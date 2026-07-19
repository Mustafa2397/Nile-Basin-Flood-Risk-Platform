"""Gradio application for the Nile Basin Flood Risk & Climate Intelligence Platform.

A production-ready ``gr.Blocks`` UI with six tabs that serve the trained
artifacts through the unified inference and visualisation modules. All heavy
data is loaded once, lazily, and cached in memory for fast interaction.

Run locally:
    python app.py
Deploy:
    Hugging Face Spaces (SDK: gradio) - see README.md.
"""
from __future__ import annotations

import functools
import os

# Disable Gradio telemetry by default (also avoids sandbox proxy noise).
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
from typing import List, Optional, Tuple

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from src.deployment import ModelRegistry
from src.eda import (basin_wide_trend, correlation_heatmap, region_comparison,
                     scenario_comparison)
from src.feature_engineering import (build_idf_features, build_pmp_features,
                                     build_timeseries_features)
from src.inference import get_predictor
from src.preprocessing import clean_idf, clean_pmp, clean_timeseries, load_raw_idf, \
    load_raw_pmp, load_raw_timeseries
from src.utils import get_logger, region_label
from src.visualization import (DASHBOARD_VIEWS, filter_timeseries,
                               render_overview, summarise_filtered)

logger = get_logger("app")

REGISTRY = ModelRegistry()
METADATA = REGISTRY.read_metadata()
PREDICTOR = get_predictor()

REGIONS: List[int] = METADATA.get("regions", [83, 99, 703, 915, 1300, 1355])
SCENARIOS: List[str] = METADATA.get("scenarios", ["hist", "rcp4.5", "rcp8.5"])
MODELS: List[str] = METADATA.get("models", ["SMHI_RCA4MOHC_HadGEM2"])
REGION_CHOICES = [(region_label(r), r) for r in REGIONS]
PRIMARY = "#185FA5"


class AppData:
    """Lazily-loaded, in-memory data cache shared by every tab."""

    def __init__(self) -> None:
        self._features: Optional[pd.DataFrame] = None
        self._idf: Optional[pd.DataFrame] = None
        self._pmp: Optional[pd.DataFrame] = None

    @property
    def features(self) -> pd.DataFrame:
        """Cleaned + feature-engineered time series (built on first access)."""
        if self._features is None:
            logger.info("Loading & engineering time-series features (first use)...")
            self._features = build_timeseries_features(
                clean_timeseries(load_raw_timeseries()))
        return self._features

    @property
    def idf(self) -> pd.DataFrame:
        """Cleaned IDF frame with log features."""
        if self._idf is None:
            self._idf = build_idf_features(clean_idf(load_raw_idf()))
        return self._idf

    @property
    def pmp(self) -> pd.DataFrame:
        """Cleaned PMP frame with log features."""
        if self._pmp is None:
            self._pmp = build_pmp_features(clean_pmp(load_raw_pmp()))
        return self._pmp


DATA = AppData()


def _empty_figure(message: str) -> go.Figure:
    """Return a blank Plotly figure carrying a centered message."""
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=16))
    fig.update_layout(template="plotly_white", height=420,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


# --------------------------------------------------------------------------- #
# Tab 2 - Flood Risk Time Machine
# --------------------------------------------------------------------------- #

def time_machine(region: int, scenario: str, model: str, view: str,
                 year_start: int, year_end: int, rolling: int,
                 threshold: float) -> Tuple[go.Figure, str]:
    """Render the selected Climate Time Machine view for a region/scenario."""
    try:
        fdf = filter_timeseries(DATA.features, region, scenario, model,
                                (int(year_start), int(year_end)))
        if fdf.empty:
            return _empty_figure("No data for the selected filters."), "No data."
        renderer = DASHBOARD_VIEWS.get(view, render_overview)
        kwargs = {}
        if view in ("Overview", "Lag Analysis"):
            kwargs = dict(rolling_window=int(rolling), flood_threshold=float(threshold))
        elif view == "Temperature":
            kwargs = dict(rolling_window=int(rolling))
        elif view == "Extremes":
            kwargs = dict(flood_threshold=float(threshold))
        fig = renderer(fdf, **kwargs)
        return fig, summarise_filtered(fdf, region, scenario, float(threshold))
    except Exception as exc:  # pragma: no cover - defensive UI guard
        logger.exception("time_machine failed")
        return _empty_figure("Error: " + str(exc)), "Error: " + str(exc)


# --------------------------------------------------------------------------- #
# Tab 3 - Flood Calculator
# --------------------------------------------------------------------------- #

def _risk_gauge(prediction) -> go.Figure:
    """Return a gauge indicator for the predicted risk confidence."""
    colors = {"Low": "#5DCAA5", "Moderate": "#EF9F27", "High": "#E24B4A"}
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(prediction.confidence * 100, 1),
        number={"suffix": "%"},
        title={"text": "Confidence - " + prediction.risk_label + " risk"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": colors.get(prediction.risk_label, PRIMARY)}}))
    fig.update_layout(height=300, template="plotly_white", margin=dict(t=60, b=10))
    return fig


def flood_calculator(region: int, duration: float, return_period: float,
                     rainfall: float) -> Tuple[str, go.Figure]:
    """Run the flood calculator and format a Markdown + gauge result."""
    try:
        pred = PREDICTOR.flood_calculator(region, duration, return_period, rainfall)
        probs = "  ".join(f"{k}: {v*100:.1f}%" for k, v in pred.class_probabilities.items())
        actions = "\n".join("- " + a for a in pred.recommendations)
        md = (
            f"### Flood Risk: **{pred.risk_label}**\n\n"
            f"**Region:** {region_label(region)}  \n"
            f"**Flood probability (predicted class):** {pred.probability*100:.1f}%  \n"
            f"**Confidence:** {pred.confidence*100:.1f}%  \n"
            f"**Class probabilities:** {probs}\n\n"
            f"**Recommended actions**\n{actions}"
        )
        return md, _risk_gauge(pred)
    except Exception as exc:
        logger.exception("flood_calculator failed")
        return "Error: " + str(exc), _empty_figure("Error")


def flood_day_forecast(region: int, scenario: str, model: str,
                       horizon_days: float) -> Tuple[str, go.Figure]:
    """Walk the day-ahead forecaster forward to estimate a likely flood day.

    Chains the trained one-day-ahead precipitation forecaster forward,
    autoregressively, over the requested horizon and evaluates the same
    trailing 3-day cumulative-rainfall thresholds used to label ``Flood_Risk``
    at training time - see :meth:`src.inference.FloodRiskPredictor.predict_flood_day`.
    """
    try:
        hist = DATA.features[
            (DATA.features["Region_ID"] == region)
            & (DATA.features["Scenario"] == scenario)
            & (DATA.features["Model"] == model)
        ]
        result = PREDICTOR.predict_flood_day(hist, region, horizon_days=int(horizon_days))
        from src.eda import flood_forecast_plot
        fig = flood_forecast_plot(result.series)

        if result.first_high_risk_day is not None:
            headline = (f"### Estimated flood day: **Day {result.first_high_risk_day}** "
                       f"({result.first_high_risk_date:%Y-%m-%d})")
        else:
            headline = (
                f"### No High-risk day predicted within the next {int(horizon_days)} days\n\n"
                f"Peak trailing 3-day rainfall: **{result.peak_trailing_sum_mm:.1f} mm** "
                f"on Day {result.peak_day} ({result.peak_date:%Y-%m-%d})."
            )
        md = (
            f"{headline}\n\n"
            f"**Region:** {region_label(region)}  \n"
            f"**Scenario / Model:** {scenario} / {model}\n\n"
            f"> ⚠️ **Confidence caveat:** this walks a day-ahead precipitation "
            f"forecaster (R² ≈ 0.13 on a held-out future period - daily rainfall "
            f"in this dataset is inherently noisy) forward autoregressively. "
            f"Treat this as an indicative trend, not a precise date - accuracy "
            f"degrades the further out it forecasts."
        )
        return md, fig
    except Exception as exc:
        logger.exception("flood_day_forecast failed")
        return "Error: " + str(exc), _empty_figure("Error")


# --------------------------------------------------------------------------- #
# Tab 4 - IDF & PMP Calculator
# --------------------------------------------------------------------------- #

def idf_pmp_calculator(region: int, scenario: str, model: str,
                       duration: float, return_period: float) -> Tuple[str, go.Figure]:
    """Predict rainfall intensity + PMP and overlay them on the IDF curves."""
    try:
        intensity = PREDICTOR.predict_idf_intensity(region, scenario, model,
                                                    duration, return_period)
        pmp = PREDICTOR.predict_pmp(region, scenario, model, duration)
        md = (
            f"### Prediction - {region_label(region)}\n\n"
            f"**Rainfall Intensity:** {intensity:.2f} mm "
            f"(duration {duration:g} min, return period {return_period:g} yr)  \n"
            f"**Probable Maximum Precipitation (PMP):** {pmp:.2f} mm"
        )
        from src.eda import idf_curves
        fig = idf_curves(DATA.idf.assign(
            Rainfall_Intensity=DATA.idf["Rainfall_Intensity"]), region, scenario, model,
            exclude_return_periods=[1000, 10000])
        fig.add_trace(go.Scatter(x=[duration], y=[intensity], mode="markers",
                                 name=f"Prediction {intensity:.1f} mm",
                                 marker=dict(color="#E24B4A", size=14, symbol="star")))
        return md, fig
    except Exception as exc:
        logger.exception("idf_pmp_calculator failed")
        return "Error: " + str(exc), _empty_figure("Error")


# --------------------------------------------------------------------------- #
# Tab 5 - Climate Dashboard
# --------------------------------------------------------------------------- #

@functools.lru_cache(maxsize=8)
def _basin_figures() -> Tuple[go.Figure, go.Figure, go.Figure]:
    """Compute and cache the basin-wide dashboard figures."""
    ts = DATA.features
    corr_cols = [c for c in ["Precipitation_mm", "Tasmax_C", "Tasmin_C",
                             "Tasmean_C", "Temp_Range_C"] if c in ts.columns]
    return (basin_wide_trend(ts), scenario_comparison(ts),
            region_comparison(ts), correlation_heatmap(ts, corr_cols,
                                                       title="Climate Correlation"))


def climate_dashboard() -> Tuple[go.Figure, go.Figure, go.Figure, go.Figure]:
    """Return the four basin-wide analytics figures."""
    try:
        return _basin_figures()
    except Exception as exc:
        logger.exception("climate_dashboard failed")
        e = _empty_figure("Error: " + str(exc))
        return e, e, e, e


# --------------------------------------------------------------------------- #
# Static content
# --------------------------------------------------------------------------- #

def _model_summary_md() -> str:
    reg = METADATA.get("regression", {})
    clf = METADATA.get("classification", {})
    best = clf.get("best", "Random Forest")
    best_metrics = clf.get("results", {}).get(best, {})
    lines = ["| Task | Model | Key metric |", "|---|---|---|"]
    for name, m in reg.items():
        if isinstance(m, dict) and "R2" in m:
            lines.append(f"| {name} | RF/GB | R² = {m['R2']} |")
    clf_metric = (f"Accuracy = {best_metrics['Accuracy']:.2%}"
                 if "Accuracy" in best_metrics else "see README")
    lines.append(f"| Flood-risk classification | {best} | {clf_metric} |")
    lines.append("| Precipitation forecasting | Sequential GB / LSTM | daily precip |")
    return "\n".join(lines)


HOME_MD = """
# \U0001f30a Nile Basin Flood Risk Prediction & Climate Intelligence Platform

An end-to-end platform that turns raw climate projections for the Nile Basin into
**actionable flood-risk intelligence** - combining classical hydrology
(IDF & PMP), machine-learning classification, and time-series forecasting.

## Workflow
```
Raw Data -> Cleaning -> Feature Engineering -> Modelling -> Evaluation
                                                   |
        +------------------------------------------+-----------------------+
        v                        v                  v                        v
   IDF / PMP             Flood-risk           Precipitation           Unified
   Regression           Classification         Forecasting           Inference
        +-----------------------+------------------+-----------> Gradio UI
```

## Datasets
- **Master_TimeSeries_Data.csv** - ~913k daily records (precipitation & temperature).
- **Master_IDF_Data.csv** - Intensity-Duration-Frequency curves.
- **Master_PMP_Data.csv** - Probable Maximum Precipitation.

Scenarios: historical, **RCP4.5** (moderate) and **RCP8.5** (high emissions).
"""

ABOUT_MD = """
## About

### Architecture
A modular `src/` package (preprocessing, feature engineering, EDA, visualization,
modeling, forecasting, evaluation, inference, deployment, utils) sits behind a
resumable training `pipeline.py` and this Gradio `app.py`. Trained artifacts are
persisted with `joblib` and served through a unified inference facade.

### Methodology
- **Leakage prevention:** all lag/rolling features are computed strictly within
  each `(Region, Scenario, Model)` group; time-series splits are chronological.
- **Imbalance handling:** `class_weight='balanced'` and per-sample weights.
- **Hydrology:** log-linearised IDF (Sherman) relationship; Weibull return periods.

### Technologies
Python, pandas, NumPy, scikit-learn, XGBoost, PyTorch Lightning (LSTM), Plotly,
Gradio, joblib.

### References
- Sherman, C.W. (1931), Frequency and intensity of excessive rainfall.
- WMO (2009), Manual on Estimation of Probable Maximum Precipitation (PMP).
- IPCC AR5 RCP scenarios.

### Authors
Nile Basin Flood Risk Team - graduation project.
"""


def build_app() -> gr.Blocks:
    """Assemble and return the Gradio Blocks application."""
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"),
                   title="Nile Basin Flood Risk Platform") as demo:
        gr.Markdown("# \U0001f30a Nile Basin Flood Risk & Climate Intelligence Platform")

        with gr.Tab("\U0001f3e0 Home"):
            gr.Markdown(HOME_MD)
            gr.Markdown("### Model Summary\n" + _model_summary_md())

        with gr.Tab("⏳ Flood Risk Time Machine"):
            with gr.Row():
                tm_region = gr.Dropdown(REGION_CHOICES, value=REGIONS[0], label="Region")
                tm_scenario = gr.Dropdown(SCENARIOS, value=SCENARIOS[-1], label="Scenario")
                tm_model = gr.Dropdown(["All"] + MODELS, value="All", label="Climate Model")
                tm_view = gr.Dropdown(list(DASHBOARD_VIEWS), value="Overview", label="View")
            with gr.Row():
                tm_y0 = gr.Number(value=2006, label="Start Year", precision=0)
                tm_y1 = gr.Number(value=2095, label="End Year", precision=0)
                tm_roll = gr.Slider(7, 365, value=30, step=7, label="Rolling Window (days)")
                tm_thr = gr.Slider(5, 100, value=20, step=5, label="Flood Threshold (mm)")
            tm_btn = gr.Button("Generate", variant="primary")
            tm_summary = gr.Textbox(label="Summary", lines=3)
            tm_plot = gr.Plot(label="Climate Time Machine")
            tm_btn.click(time_machine,
                         [tm_region, tm_scenario, tm_model, tm_view, tm_y0, tm_y1, tm_roll, tm_thr],
                         [tm_plot, tm_summary])

        with gr.Tab("\U0001f9ee Flood Calculator"):
            with gr.Row():
                fc_region = gr.Dropdown(REGION_CHOICES, value=REGIONS[0], label="Region")
                fc_dur = gr.Slider(5, 1440, value=60, step=5, label="Storm Duration (min)")
            with gr.Row():
                fc_rp = gr.Slider(1, 1000, value=10, step=1, label="Return Period (yr)")
                fc_rain = gr.Slider(0, 200, value=45, step=1, label="Rainfall (mm)")
            fc_btn = gr.Button("Calculate Flood Risk", variant="primary")
            fc_md = gr.Markdown()
            fc_gauge = gr.Plot(label="Risk Gauge")
            fc_btn.click(flood_calculator, [fc_region, fc_dur, fc_rp, fc_rain], [fc_md, fc_gauge])

            gr.Markdown("---\n#### \U0001f4c5 Flood-Day Outlook (experimental)")
            with gr.Row():
                fd_scenario = gr.Dropdown(SCENARIOS, value=SCENARIOS[-1], label="Scenario")
                fd_model = gr.Dropdown(MODELS, value=MODELS[0], label="Climate Model")
                fd_horizon = gr.Slider(7, 90, value=30, step=1, label="Forecast Horizon (days)")
            fd_btn = gr.Button("Estimate Flood Day", variant="secondary")
            fd_md = gr.Markdown()
            fd_plot = gr.Plot(label="Flood-Day Outlook")
            fd_btn.click(flood_day_forecast,
                        [fc_region, fd_scenario, fd_model, fd_horizon], [fd_md, fd_plot])

        with gr.Tab("\U0001f4c8 IDF & PMP Calculator"):
            with gr.Row():
                ip_region = gr.Dropdown(REGION_CHOICES, value=REGIONS[0], label="Region")
                ip_scenario = gr.Dropdown(SCENARIOS, value=SCENARIOS[-1], label="Scenario")
                ip_model = gr.Dropdown(MODELS, value=MODELS[0], label="Climate Model")
            with gr.Row():
                ip_dur = gr.Slider(5, 1440, value=60, step=5, label="Storm Duration (min)")
                ip_rp = gr.Slider(1, 1000, value=10, step=1, label="Return Period (yr)")
            ip_btn = gr.Button("Predict", variant="primary")
            ip_md = gr.Markdown()
            ip_plot = gr.Plot(label="IDF Curves + Prediction")
            ip_btn.click(idf_pmp_calculator,
                         [ip_region, ip_scenario, ip_model, ip_dur, ip_rp], [ip_md, ip_plot])

        with gr.Tab("\U0001f30d Climate Dashboard"):
            cd_btn = gr.Button("Load Basin-Wide Analytics", variant="primary")
            with gr.Row():
                cd_trend = gr.Plot(label="Basin Trend (RCP4.5 vs RCP8.5)")
                cd_scenario = gr.Plot(label="Scenario Comparison")
            with gr.Row():
                cd_region = gr.Plot(label="Regional Comparison")
                cd_corr = gr.Plot(label="Climate Correlation")
            cd_btn.click(climate_dashboard, [], [cd_trend, cd_scenario, cd_region, cd_corr])

        with gr.Tab("ℹ️ About"):
            gr.Markdown(ABOUT_MD)

    return demo


demo = build_app()

if __name__ == "__main__":
    demo.launch()
