"""Reusable visualisation library (Matplotlib + Plotly).

Every dashboard chart from the original ipywidgets notebooks is refactored here
into a *pure* function: it takes a filtered DataFrame plus plain parameters and
returns a Plotly ``Figure``. No global state, no widgets, no side effects — which
makes the same functions usable from Gradio, notebooks or tests.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # headless backend for servers / Spaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .utils import CONFIG, get_logger, region_label

logger = get_logger(__name__)

# Consistent palette across the whole platform.
PALETTE = {
    "primary": "#185FA5", "accent": "#D85A30", "danger": "#E24B4A",
    "green": "#5DCAA5", "purple": "#7F77DD", "light": "#B5D4F4",
    "sand": "#F5C4B3", "indigo": "#3C3489",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

PLOTLY_LAYOUT = dict(
    template="plotly_white", hovermode="x unified", height=720,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    margin=dict(t=80, b=40),
)


def _apply_layout(fig: go.Figure, title: str) -> go.Figure:
    """Apply the shared Plotly layout and a title."""
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=15)))
    return fig


def save_figure(fig, name: str, directory: Optional[Path] = None) -> Path:
    """Persist a Matplotlib or Plotly figure to the figures/ directory.

    Args:
        fig: A Matplotlib ``Figure`` or Plotly ``Figure``.
        name: File stem (extension chosen automatically).
        directory: Override output directory.

    Returns:
        Path to the written file.
    """
    directory = directory or CONFIG.paths.figures
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(fig, go.Figure):
        out = directory / f"{name}.html"
        fig.write_html(str(out))
    else:
        out = directory / f"{name}.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
    logger.debug("Saved figure %s", out.name)
    return out


# --------------------------------------------------------------------------- #
# Filtering helper shared by dashboards
# --------------------------------------------------------------------------- #

def filter_timeseries(df: pd.DataFrame, region: int, scenario: str,
                      model: str = "All",
                      year_range: Optional[tuple] = None) -> pd.DataFrame:
    """Filter the time-series frame by region/scenario/model/year range.

    Args:
        df: Feature-engineered time-series frame.
        region: ``Region_ID`` to keep.
        scenario: Scenario string (e.g. ``rcp4.5``).
        model: Climate model or ``"All"``.
        year_range: Optional ``(start_year, end_year)`` inclusive.

    Returns:
        A filtered, date-sorted copy.
    """
    mask = (df["Region_ID"] == region) & (df["Scenario"] == scenario)
    if model and model != "All":
        mask &= (df["Model"] == model)
    if year_range:
        mask &= (df["Year"] >= year_range[0]) & (df["Year"] <= year_range[1])
    return df[mask].copy().sort_values("Date")


# --------------------------------------------------------------------------- #
# Dashboard renderers (return Plotly figures)
# --------------------------------------------------------------------------- #

def render_overview(fdf: pd.DataFrame, rolling_window: int = 30,
                    flood_threshold: float = 20.0,
                    chart_type: str = "Both", show_extremes: bool = True,
                    show_anomaly: bool = False) -> go.Figure:
    """Precipitation timeline, seasonality, annual totals and exceedance."""
    precip, dates = fdf["Precipitation_mm"], fdf["Date"]
    rolling_avg = precip.rolling(window=rolling_window, min_periods=1).mean()
    flood_mask = precip >= flood_threshold

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Precipitation Timeline", "Monthly Seasonality (Mean ± Std)",
                        "Annual Totals + Trend",
                        "Anomaly from Mean" if show_anomaly else "Exceedance Probability"),
        row_heights=[0.6, 0.4], horizontal_spacing=0.1, vertical_spacing=0.15)

    if chart_type in ("Bar", "Both"):
        fig.add_trace(go.Bar(x=dates, y=precip, name="Daily Precip",
                             marker_color=PALETTE["light"], opacity=0.5), row=1, col=1)
    if chart_type in ("Line", "Both"):
        fig.add_trace(go.Scatter(x=dates, y=rolling_avg, mode="lines",
                                 name=f"{rolling_window}d Avg",
                                 line=dict(color=PALETTE["primary"], width=2)), row=1, col=1)
    if show_extremes and flood_mask.any():
        fig.add_trace(go.Scatter(x=dates[flood_mask], y=precip[flood_mask], mode="markers",
                                 name=f"Flood ≥{flood_threshold:g}mm",
                                 marker=dict(color=PALETTE["danger"], size=5)), row=1, col=1)
    fig.add_hline(y=flood_threshold, line_dash="dash", line_color=PALETTE["danger"], row=1, col=1)

    monthly = fdf.groupby("Month")["Precipitation_mm"].agg(["mean", "std"]).reset_index()
    fig.add_trace(go.Bar(x=[MONTHS[m - 1] for m in monthly["Month"]], y=monthly["mean"],
                         error_y=dict(type="data", array=monthly["std"].fillna(0), visible=True),
                         name="Monthly Mean", marker_color=PALETTE["green"]), row=1, col=2)

    annual = fdf.groupby("Year")["Precipitation_mm"].sum().reset_index()
    if len(annual) >= 2:
        trend = np.polyfit(annual["Year"], annual["Precipitation_mm"], 1)
        fig.add_trace(go.Scatter(x=annual["Year"], y=np.poly1d(trend)(annual["Year"]),
                                 mode="lines", name="Trend",
                                 line=dict(color=PALETTE["indigo"], width=2, dash="dot")), row=2, col=1)
    fig.add_trace(go.Bar(x=annual["Year"], y=annual["Precipitation_mm"],
                         name="Annual Total", marker_color=PALETTE["purple"]), row=2, col=1)

    if show_anomaly:
        anomaly = precip - precip.mean()
        fig.add_trace(go.Bar(x=dates, y=anomaly, name="Anomaly", showlegend=False,
                             marker_color=[PALETTE["danger"] if v > 0 else PALETTE["primary"]
                                           for v in anomaly]), row=2, col=2)
        fig.add_hline(y=0, line_color="gray", line_width=1, row=2, col=2)
    else:
        sp = np.sort(precip.values)[::-1]
        ex = np.arange(1, len(sp) + 1) / max(len(sp), 1) * 100
        fig.add_trace(go.Scatter(x=sp, y=ex, mode="lines", name="Exceedance %",
                                 line=dict(color=PALETTE["accent"], width=2)), row=2, col=2)
        fig.add_vline(x=flood_threshold, line_dash="dash", line_color=PALETTE["danger"], row=2, col=2)

    return _apply_layout(fig, "Climate Time Machine — Overview")


def render_temperature(fdf: pd.DataFrame, temp_col: str = "Tasmean_C",
                       rolling_window: int = 30) -> go.Figure:
    """Temperature vs precipitation: dual axis, scatter, profiles and range."""
    precip, temp, dates = fdf["Precipitation_mm"], fdf[temp_col], fdf["Date"]
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(f"Precipitation vs {temp_col} (Dual Axis)",
                        f"Scatter: {temp_col} vs Precipitation",
                        "Monthly Mean Temperature Profile",
                        "Temp Range (Tasmax − Tasmin)"),
        specs=[[{"secondary_y": True}, {}], [{}, {}]],
        row_heights=[0.55, 0.45], horizontal_spacing=0.1, vertical_spacing=0.15)

    fig.add_trace(go.Bar(x=dates, y=precip, name="Precip (mm)",
                         marker_color=PALETTE["light"], opacity=0.6), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=temp.rolling(30, min_periods=1).mean(), mode="lines",
                             name=f"{temp_col} 30d avg", line=dict(color=PALETTE["accent"], width=2)),
                  row=1, col=1, secondary_y=True)

    fig.add_trace(go.Scatter(x=temp, y=precip, mode="markers", name="Daily points",
                             marker=dict(color=PALETTE["purple"], size=3, opacity=0.4)), row=1, col=2)
    if temp.notna().sum() > 2:
        m, b = np.polyfit(temp.fillna(temp.mean()), precip, 1)
        xr = np.linspace(temp.min(), temp.max(), 100)
        fig.add_trace(go.Scatter(x=xr, y=m * xr + b, mode="lines", name="Linear fit",
                                 line=dict(color=PALETTE["accent"], width=2)), row=1, col=2)

    prof_cols = [c for c in ["Tasmax_C", "Tasmean_C", "Tasmin_C"] if c in fdf.columns]
    if prof_cols:
        monthly = fdf.groupby("Month")[prof_cols].mean().reset_index()
        for col, color in zip(prof_cols, [PALETTE["danger"], "#EF9F27", PALETTE["primary"]]):
            fig.add_trace(go.Scatter(x=[MONTHS[m - 1] for m in monthly["Month"]], y=monthly[col],
                                     mode="lines+markers", name=col.replace("_C", ""),
                                     line=dict(color=color, width=2)), row=2, col=1)

    if "Temp_Range_C" in fdf.columns:
        tr = fdf["Temp_Range_C"].rolling(rolling_window, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=dates, y=tr, mode="lines", name="Temp Range avg",
                                 line=dict(color="#BA7517", width=2), fill="tozeroy",
                                 fillcolor="rgba(186,117,23,0.15)"), row=2, col=2)

    return _apply_layout(fig, "Climate Time Machine — Temperature")


def render_lag_analysis(fdf: pd.DataFrame, lag_col: str = "Precip_Lag1",
                        rolling_window: int = 30, flood_threshold: float = 20.0,
                        show_extremes: bool = True) -> go.Figure:
    """Lag features, correlation scatter and cumulative-sum flood patterns."""
    precip, dates = fdf["Precipitation_mm"], fdf["Date"]
    lag_val = fdf[lag_col]
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(f"Precipitation vs {lag_col}", "Scatter: Lag vs Next-Day Precip",
                        "3-Day Cumulative Sum vs Daily", "Lag Features — Monthly Mean"),
        row_heights=[0.55, 0.45], horizontal_spacing=0.1, vertical_spacing=0.15)

    fig.add_trace(go.Scatter(x=dates, y=precip.rolling(rolling_window, min_periods=1).mean(),
                             mode="lines", name="Precip avg",
                             line=dict(color=PALETTE["primary"], width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=lag_val.rolling(rolling_window, min_periods=1).mean(),
                             mode="lines", name=f"{lag_col} avg",
                             line=dict(color=PALETTE["accent"], width=2, dash="dot")), row=1, col=1)

    valid = fdf[[lag_col, "Precipitation_mm"]].dropna()
    fig.add_trace(go.Scatter(x=valid[lag_col], y=valid["Precipitation_mm"], mode="markers",
                             name="Daily points", marker=dict(color=PALETTE["green"], size=3, opacity=0.4)),
                  row=1, col=2)
    if len(valid) > 2:
        m, b = np.polyfit(valid[lag_col], valid["Precipitation_mm"], 1)
        corr = valid[lag_col].corr(valid["Precipitation_mm"])
        xr = np.linspace(valid[lag_col].min(), valid[lag_col].max(), 100)
        fig.add_trace(go.Scatter(x=xr, y=m * xr + b, mode="lines", name=f"Fit (r={corr:.2f})",
                                 line=dict(color=PALETTE["indigo"], width=2)), row=1, col=2)

    if "Precip_3Days_Sum" in fdf.columns:
        fig.add_trace(go.Bar(x=dates, y=fdf["Precip_3Days_Sum"], name="3-Day Sum",
                             marker_color=PALETTE["sand"], opacity=0.7), row=2, col=1)
        fig.add_trace(go.Scatter(x=dates, y=precip, mode="lines", name="Daily Precip",
                                 line=dict(color=PALETTE["primary"], width=1.5)), row=2, col=1)
        if show_extremes:
            fm = fdf["Precip_3Days_Sum"] >= flood_threshold * 3
            if fm.any():
                fig.add_trace(go.Scatter(x=dates[fm], y=fdf["Precip_3Days_Sum"][fm], mode="markers",
                                         name="3-Day Flood Risk",
                                         marker=dict(color=PALETTE["danger"], size=5, symbol="diamond")),
                              row=2, col=1)

    lag_cols = [c for c in ["Precip_Lag1", "Precip_Lag2", "Precip_Lag3", "Precip_3Days_Sum"]
                if c in fdf.columns]
    if lag_cols:
        ml = fdf.groupby("Month")[lag_cols].mean().reset_index()
        for col, color in zip(lag_cols, [PALETTE["primary"], PALETTE["green"], PALETTE["accent"], PALETTE["purple"]]):
            fig.add_trace(go.Scatter(x=[MONTHS[m - 1] for m in ml["Month"]], y=ml[col],
                                     mode="lines+markers", name=col), row=2, col=2)

    return _apply_layout(fig, "Climate Time Machine — Lag Analysis")


def render_seasonality(fdf: pd.DataFrame) -> go.Figure:
    """Cyclical encoding, month × year heatmap, wet days and period comparison."""
    precip = fdf["Precipitation_mm"]
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Cyclical Encoding (colored by Precip)",
                        "Mean Precip by Month × Year", "Wet Days per Month (>1mm)",
                        "Period Comparison"),
        row_heights=[0.5, 0.5], horizontal_spacing=0.12, vertical_spacing=0.18)

    if {"Month_sin", "Month_cos"}.issubset(fdf.columns):
        fig.add_trace(go.Scatter(x=fdf["Month_sin"], y=fdf["Month_cos"], mode="markers",
                                 name="Month cycle",
                                 marker=dict(color=precip, colorscale="Blues", size=4, opacity=0.6,
                                             colorbar=dict(title="mm", x=0.45, len=0.5))), row=1, col=1)

    pivot = fdf.groupby(["Year", "Month"])["Precipitation_mm"].mean().reset_index()
    wide = pivot.pivot(index="Month", columns="Year", values="Precipitation_mm")
    fig.add_trace(go.Heatmap(z=wide.values, x=wide.columns, y=[MONTHS[m - 1] for m in wide.index],
                             colorscale="YlGnBu", colorbar=dict(title="mm", x=1.0, len=0.5)), row=1, col=2)

    wet = fdf.assign(wet=(fdf["Precipitation_mm"] > 1).astype(int)).groupby("Month")["wet"].mean() * 30
    fig.add_trace(go.Bar(x=[MONTHS[m - 1] for m in wet.index], y=wet.values,
                         name="Avg Wet Days/Month", marker_color="#1D9E75"), row=2, col=1)

    if "Period" in fdf.columns and fdf["Period"].nunique() > 1:
        pm = fdf.groupby(["Period", "Month"])["Precipitation_mm"].mean().reset_index()
        for period in fdf["Period"].unique():
            sub = pm[pm["Period"] == period]
            fig.add_trace(go.Scatter(x=[MONTHS[m - 1] for m in sub["Month"]], y=sub["Precipitation_mm"],
                                     mode="lines+markers", name=str(period)), row=2, col=2)
    else:
        mid = int(fdf["Year"].median())
        for label, mask, color in [(f"Pre-{mid}", fdf["Year"] < mid, PALETTE["primary"]),
                                    (f"Post-{mid}", fdf["Year"] >= mid, PALETTE["danger"])]:
            sub = fdf[mask].groupby("Month")["Precipitation_mm"].mean()
            fig.add_trace(go.Scatter(x=[MONTHS[m - 1] for m in sub.index], y=sub.values,
                                     mode="lines+markers", name=label,
                                     line=dict(color=color, width=2)), row=2, col=2)

    return _apply_layout(fig, "Climate Time Machine — Seasonality")


def render_extremes(fdf: pd.DataFrame, flood_threshold: float = 20.0) -> go.Figure:
    """Flood-event deep dive: timeline, intensity, annual counts, return period."""
    precip, dates = fdf["Precipitation_mm"], fdf["Date"]
    flood_mask = precip >= flood_threshold
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(f"Flood Events Timeline (≥{flood_threshold:g}mm)",
                        "Flood Intensity Distribution", "Annual Flood Day Count",
                        "Return Period Estimate"),
        row_heights=[0.55, 0.45], horizontal_spacing=0.1, vertical_spacing=0.15)

    fig.add_trace(go.Scatter(x=dates, y=precip, mode="lines", name="Daily Precip",
                             line=dict(color=PALETTE["light"], width=1)), row=1, col=1)
    if flood_mask.any():
        fig.add_trace(go.Scatter(x=dates[flood_mask], y=precip[flood_mask], mode="markers",
                                 name="Flood Event", marker=dict(color=PALETTE["danger"], size=6)),
                      row=1, col=1)
        fig.add_trace(go.Histogram(x=precip[flood_mask], nbinsx=30, name="Flood Intensity",
                                   marker_color="#F09595"), row=1, col=2)
    fig.add_hline(y=flood_threshold, line_dash="dash", line_color=PALETTE["danger"], row=1, col=1)

    af = fdf.assign(f=(precip >= flood_threshold).astype(int)).groupby("Year")["f"].sum().reset_index()
    fig.add_trace(go.Bar(x=af["Year"], y=af["f"], name="Flood Days/Year",
                         marker_color=PALETTE["sand"]), row=2, col=1)
    if len(af) >= 2:
        tr = np.polyfit(af["Year"], af["f"], 1)
        fig.add_trace(go.Scatter(x=af["Year"], y=np.poly1d(tr)(af["Year"]), mode="lines",
                                 name="Trend", line=dict(color=PALETTE["accent"], width=2, dash="dot")),
                      row=2, col=1)

    sp = np.sort(precip.values)[::-1]
    n = len(sp)
    rp = (n + 1) / np.arange(1, n + 1)  # Weibull plotting position
    fig.add_trace(go.Scatter(x=rp, y=sp, mode="lines", name="Return Period",
                             line=dict(color=PALETTE["indigo"], width=2)), row=2, col=2)
    fig.update_xaxes(title_text="Return Period (years)", type="log", row=2, col=2)

    return _apply_layout(fig, "Climate Time Machine — Extremes")


#: Registry so callers can dispatch by view name.
DASHBOARD_VIEWS: Dict[str, callable] = {
    "Overview": render_overview,
    "Temperature": render_temperature,
    "Lag Analysis": render_lag_analysis,
    "Seasonality": render_seasonality,
    "Extremes": render_extremes,
}


def summarise_filtered(fdf: pd.DataFrame, region: int, scenario: str,
                       flood_threshold: float = 20.0) -> str:
    """Return a compact multi-line text summary for a filtered slice."""
    if fdf.empty:
        return "No data for the selected filters."
    precip = fdf["Precipitation_mm"]
    flood_mask = precip >= flood_threshold
    annual_avg = fdf.groupby("Year")["Precipitation_mm"].sum().mean()
    wettest = MONTHS[fdf.groupby("Month")["Precipitation_mm"].mean().idxmax() - 1]
    return (
        f"Region {region_label(region)} | {scenario} | "
        f"{int(fdf['Year'].min())}–{int(fdf['Year'].max())}\n"
        f"Precip → mean {precip.mean():.2f} mm | max {precip.max():.1f} mm | "
        f"annual avg {annual_avg:.1f} mm | wettest month {wettest}\n"
        f"Flood days (≥{flood_threshold:g}mm): {int(flood_mask.sum())} / {len(fdf)} "
        f"({100 * flood_mask.mean():.1f}%)"
    )


__all__ = [
    "PALETTE", "MONTHS", "save_figure", "filter_timeseries",
    "render_overview", "render_temperature", "render_lag_analysis",
    "render_seasonality", "render_extremes", "DASHBOARD_VIEWS", "summarise_filtered",
]
