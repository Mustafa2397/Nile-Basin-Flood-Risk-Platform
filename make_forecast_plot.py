"""Plot predicted vs actual daily precipitation for one region/scenario.

Usage:
    python make_forecast_plot.py                 # defaults: region 703, rcp8.5
    python make_forecast_plot.py 1355 rcp4.5
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.feature_engineering import build_timeseries_features
from src.inference import get_predictor
from src.preprocessing import clean_timeseries, load_raw_timeseries
from src.utils import CONFIG, region_label
from src.visualization import filter_timeseries

# Valid scenario strings in the data are EXACTLY: "hist", "rcp4.5", "rcp8.5".
region = int(sys.argv[1]) if len(sys.argv) > 1 else 703
scenario = sys.argv[2] if len(sys.argv) > 2 else "rcp8.5"
smooth = 30  # rolling-mean window (days) for readability

# 1. Build features and pick ONE climate model (avoids duplicate dates).
features = build_timeseries_features(clean_timeseries(load_raw_timeseries()))
model = sorted(features["Model"].unique())[0]
fdf = filter_timeseries(features, region, scenario, model)

if fdf.empty:
    valid = sorted(features["Scenario"].unique())
    raise SystemExit(
        f"No rows for region={region}, scenario='{scenario}'. "
        f"Valid scenarios are {valid} (note the dot in rcp4.5 / rcp8.5)."
    )

# 2. Predict the full series and guard against an empty result.
service = get_predictor().forecast_service()
if service is None:
    raise SystemExit("Forecast artifacts missing. Run: python pipeline.py --stage forecast")
res = service.predict_series(fdf)
if res.empty:
    raise SystemExit("Forecast returned no rows (not enough history for the window).")

# 3. Smooth for readability (daily precipitation is very noisy) and plot.
res = res.sort_values("Date")
actual = res["actual"].rolling(smooth, min_periods=1).mean()
predicted = res["predicted"].rolling(smooth, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(res["Date"], actual, label=f"Actual ({smooth}d avg)", color="#185FA5", lw=1.5)
ax.plot(res["Date"], predicted, label=f"Predicted ({smooth}d avg)", color="#5DCAA5", lw=1.5)
ax.set_title(f"Precipitation Forecast vs Actual — {region_label(region)} · {scenario}")
ax.set_xlabel("Date"); ax.set_ylabel("Precipitation (mm/day)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()

out = CONFIG.paths.figures / "forecast_vs_actual.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"Saved {out}  ({len(res):,} points)")
