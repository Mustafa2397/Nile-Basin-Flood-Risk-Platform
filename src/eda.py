"""Exploratory Data Analysis as a library of reusable, side-effect-free functions.

Each function returns a figure (Plotly or Matplotlib) and/or a DataFrame so the
same analysis can be embedded in the Gradio app, rendered in a notebook, or
snapshotted to ``figures/`` via :func:`~src.visualization.save_figure`.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .utils import get_logger, region_label

logger = get_logger(__name__)

#: Cap on the number of points passed to a single interactive figure. Plotly
#: embeds raw data in the HTML, so large frames are down-sampled first to keep
#: figures fast to render and small on disk (statistics stay representative).
MAX_PLOT_POINTS = 40_000


def _sample_for_plot(df: pd.DataFrame, n: int = MAX_PLOT_POINTS) -> pd.DataFrame:
    """Return a reproducible random sample if ``df`` exceeds ``n`` rows."""
    if len(df) > n:
        return df.sample(n=n, random_state=42)
    return df


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column overview: dtype, nulls, null %, uniques, sample.

    Args:
        df: Any DataFrame.

    Returns:
        Overview DataFrame indexed by column name.
    """
    n = len(df)
    rows = []
    for col in df.columns:
        nulls = int(df[col].isna().sum())
        rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "nulls": nulls,
            "null_pct": round(100 * nulls / n, 2) if n else 0.0,
            "unique": int(df[col].nunique(dropna=True)),
            "sample": df[col].dropna().iloc[0] if df[col].notna().any() else None,
        })
    return pd.DataFrame(rows).set_index("column")


def summary_statistics(df: pd.DataFrame, numeric_only: bool = True) -> pd.DataFrame:
    """Return descriptive statistics, transposed for readability."""
    desc = df.describe(include=None if numeric_only else "all").T
    return desc.round(3)


def missing_values_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return columns with missing values sorted by count (empty if none)."""
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    return miss.rename("missing").to_frame().assign(
        pct=lambda d: (100 * d["missing"] / len(df)).round(2))


def correlation_heatmap(df: pd.DataFrame, columns: Optional[List[str]] = None,
                        title: str = "Correlation Heatmap") -> go.Figure:
    """Plotly correlation heatmap over numeric columns.

    Args:
        df: Source data.
        columns: Restrict to these columns (defaults to all numeric).
        title: Figure title.

    Returns:
        A Plotly heatmap figure.
    """
    num = df[columns] if columns else df.select_dtypes(include=np.number)
    corr = num.corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, aspect="auto", title=title)
    fig.update_layout(template="plotly_white", height=600)
    return fig


def distribution_plot(df: pd.DataFrame, column: str, bins: int = 50,
                      log_y: bool = False) -> go.Figure:
    """Histogram of a single numeric column.

    Args:
        df: Source data.
        column: Column to plot.
        bins: Histogram bin count.
        log_y: Use a logarithmic y-axis (useful for heavy-tailed rainfall).

    Returns:
        A Plotly histogram figure.
    """
    fig = px.histogram(_sample_for_plot(df), x=column, nbins=bins,
                       title="Distribution - " + column,
                       color_discrete_sequence=["#185FA5"])
    fig.update_layout(template="plotly_white", height=430,
                      yaxis_type="log" if log_y else "linear")
    return fig


def outlier_boxplot(df: pd.DataFrame, value: str, by: Optional[str] = None,
                    log_y: bool = False) -> go.Figure:
    """Box plot for outlier inspection, optionally grouped by a category."""
    title = "Outlier Analysis - " + value + (" by " + by if by else "")
    fig = px.box(_sample_for_plot(df), x=by, y=value, title=title,
                 color_discrete_sequence=["#5DCAA5"])
    fig.update_layout(template="plotly_white", height=460,
                      yaxis_type="log" if log_y else "linear")
    return fig


def basin_wide_trend(ts_df: pd.DataFrame, scenarios=("rcp4.5", "rcp8.5")) -> go.Figure:
    """Basin-wide monthly-mean precipitation trend per scenario."""
    daily = ts_df.groupby(["Date", "Scenario"])["Precipitation_mm"].mean().reset_index()
    fig = go.Figure()
    for scenario in scenarios:
        sub = daily[daily["Scenario"] == scenario].set_index("Date")
        if sub.empty:
            continue
        monthly = sub["Precipitation_mm"].resample("ME").mean()
        fig.add_trace(go.Scatter(x=monthly.index, y=monthly.values, mode="lines",
                                 name=scenario, line=dict(width=1.6)))
    fig.update_layout(template="plotly_white", height=460,
                      title="Average Monthly Precipitation - Nile Basin (RCP4.5 vs RCP8.5)",
                      yaxis_title="Avg Precipitation (mm)")
    return fig


def scenario_comparison(ts_df: pd.DataFrame) -> go.Figure:
    """Monthly precipitation distribution grouped by scenario (box plot)."""
    fig = px.box(_sample_for_plot(ts_df), x="Month", y="Precipitation_mm",
                 color="Scenario", title="Monthly Precipitation Distribution by Scenario",
                 points=False, color_discrete_sequence=["#185FA5", "#D85A30"])
    fig.update_layout(template="plotly_white", height=480)
    return fig


def region_comparison(ts_df: pd.DataFrame) -> go.Figure:
    """Mean annual precipitation per region (bar chart)."""
    annual = (ts_df.groupby(["Region_ID", "Year"])["Precipitation_mm"].sum()
              .groupby("Region_ID").mean().reset_index())
    annual["Region"] = annual["Region_ID"].map(region_label)
    fig = px.bar(annual.sort_values("Precipitation_mm"), x="Region", y="Precipitation_mm",
                 title="Mean Annual Precipitation by Region",
                 color="Precipitation_mm", color_continuous_scale="Blues")
    fig.update_layout(template="plotly_white", height=460, yaxis_title="Mean Annual Precip (mm)")
    return fig


def idf_curves(idf_df: pd.DataFrame, region: int, scenario: str,
               model: Optional[str] = None,
               exclude_return_periods: Optional[List[float]] = None) -> go.Figure:
    """Classic IDF curves (intensity vs duration for each return period).

    Args:
        idf_df: Feature-engineered IDF frame.
        region: Region id to filter on.
        scenario: Climate scenario to filter on.
        model: Optional climate model to filter on.
        exclude_return_periods: Optional list of return periods (years) to
            omit from the plot, e.g. ``[1000, 10000]`` to declutter rare,
            extreme-tail curves from an interactive view.

    Returns:
        A Plotly figure with one trace per remaining return period.
    """
    mask = (idf_df["Region_ID"] == region) & (idf_df["Scenario"] == scenario)
    if model:
        mask &= (idf_df["Model"] == model)
    subset = idf_df[mask]
    if exclude_return_periods:
        subset = subset[~subset["Return_Period"].isin(exclude_return_periods)]
    fig = go.Figure()
    for rp, g in subset.groupby("Return_Period"):
        g = g.sort_values("Storm_Duration")
        fig.add_trace(go.Scatter(x=g["Storm_Duration"], y=g["Rainfall_Intensity"],
                                 mode="lines+markers", name=format(rp, "g") + "-yr"))
    fig.update_layout(template="plotly_white", height=520,
                      title="IDF Curves - " + region_label(region) + " (" + str(scenario) + ")",
                      xaxis=dict(title="Storm Duration (min)", type="log"),
                      yaxis=dict(title="Rainfall Intensity (mm)", type="log"))
    return fig


def pmp_curves(pmp_df: pd.DataFrame, region: int,
               scenario: Optional[str] = None) -> go.Figure:
    """PMP vs storm duration curves per climate model."""
    mask = pmp_df["Region_ID"] == region
    if scenario:
        mask &= (pmp_df["Scenario"] == scenario)
    subset = pmp_df[mask]
    fig = go.Figure()
    for mdl, g in subset.groupby("Model"):
        g = g.sort_values("Storm_Duration")
        fig.add_trace(go.Scatter(x=g["Storm_Duration"], y=g["PMP_mm"],
                                 mode="lines+markers", name=str(mdl)))
    fig.update_layout(template="plotly_white", height=520,
                      title="PMP Curves - " + region_label(region),
                      xaxis_title="Storm Duration (min)", yaxis_title="PMP (mm)")
    return fig


def flood_forecast_plot(series: pd.DataFrame) -> go.Figure:
    """Plot the walk-forward flood-day outlook with Low/Moderate/High bands.

    Args:
        series: Output of ``FloodRiskPredictor.predict_flood_day().series`` —
            must contain ``Date`` and ``Precip_3Day_Trailing_Sum`` columns.

    Returns:
        A Plotly figure with the forecast trace and the two threshold lines
        used to classify Flood_Risk (Low / Moderate / High).
    """
    from .utils import CONFIG

    low, high = CONFIG.flood_risk_thresholds
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series["Date"], y=series["Precip_3Day_Trailing_Sum"],
        mode="lines+markers", name="Forecast trailing 3-day rain (mm)",
        line=dict(color="#185FA5")))
    fig.add_hline(y=low, line_dash="dash", line_color="#EF9F27",
                 annotation_text=f"Moderate threshold ({low:g} mm)")
    fig.add_hline(y=high, line_dash="dash", line_color="#E24B4A",
                 annotation_text=f"High threshold ({high:g} mm)")
    fig.update_layout(template="plotly_white", height=380,
                      title="Flood-Day Outlook — Forecast Trailing 3-Day Rainfall",
                      xaxis_title="Date", yaxis_title="Trailing 3-Day Rainfall (mm)")
    return fig


def feature_importance_plot(names: List[str], importances: List[float],
                            title: str = "Feature Importance") -> go.Figure:
    """Horizontal bar chart of feature importances, sorted ascending."""
    order = np.argsort(importances)
    fig = go.Figure(go.Bar(
        x=np.asarray(importances)[order], y=np.asarray(names)[order],
        orientation="h", marker_color="#185FA5"))
    fig.update_layout(template="plotly_white", height=max(320, 26 * len(names)),
                      title=title, xaxis_title="Importance")
    return fig


def run_full_eda(datasets: Dict[str, pd.DataFrame], save: bool = True) -> Dict[str, go.Figure]:
    """Generate and (optionally) persist the standard EDA figure set.

    Args:
        datasets: Dict with ``idf``, ``pmp`` and ``timeseries`` frames.
        save: Whether to write each figure to ``figures/``.

    Returns:
        Mapping of figure name -> Plotly figure.
    """
    from .visualization import save_figure  # local import avoids a cycle

    ts, idf, pmp = datasets["timeseries"], datasets["idf"], datasets["pmp"]
    sample_region = int(idf["Region_ID"].iloc[0])
    sample_scenario = idf["Scenario"].iloc[0]

    ts_corr_cols = [c for c in ["Precipitation_mm", "Tasmax_C", "Tasmin_C",
                                "Tasmean_C", "Temp_Range_C"] if c in ts.columns]
    figs: Dict[str, go.Figure] = {
        "basin_trend": basin_wide_trend(ts),
        "scenario_comparison": scenario_comparison(ts),
        "region_comparison": region_comparison(ts),
        "precip_distribution": distribution_plot(ts, "Precipitation_mm", log_y=True),
        "idf_intensity_distribution": distribution_plot(idf, "Rainfall_Intensity"),
        "pmp_distribution": distribution_plot(pmp, "PMP_mm"),
        "idf_curves": idf_curves(idf, sample_region, sample_scenario),
        "pmp_curves": pmp_curves(pmp, sample_region),
        "ts_correlation": correlation_heatmap(ts, ts_corr_cols,
                                              title="Time-Series Correlation"),
    }
    if save:
        for name, fig in figs.items():
            save_figure(fig, "eda_" + name)
    logger.info("Generated %s EDA figures", len(figs))
    return figs


__all__ = [
    "dataset_overview", "summary_statistics", "missing_values_report",
    "correlation_heatmap", "distribution_plot", "outlier_boxplot",
    "basin_wide_trend", "scenario_comparison", "region_comparison",
    "idf_curves", "pmp_curves", "flood_forecast_plot", "feature_importance_plot",
    "run_full_eda",
]
