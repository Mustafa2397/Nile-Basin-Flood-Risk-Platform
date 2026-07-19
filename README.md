---
title: Nile Basin Flood Risk Prediction
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
python_version: "3.10.13"
pinned: false
license: mit
---

# 🌊 Nile Basin Flood Risk Prediction & Climate Intelligence Platform

A production-grade Data Science / ML / Deep Learning / MLOps platform that turns
raw Nile-Basin climate projections into **actionable flood-risk intelligence**.
It consolidates four research notebooks into one clean, modular, deployable
project served through an interactive **Gradio** application.

> **Live app:** deploy to Hugging Face Spaces (SDK: *gradio*). The repository is
> deployable immediately — no manual modification required.

---

## ✨ Features

| Capability | Description |
|---|---|
| **IDF regression** | Predict rainfall **Intensity** from storm duration & return period. |
| **PMP regression** | Predict **Probable Maximum Precipitation**. |
| **Flood-risk classification** | Multi-class (Low / Moderate / High) with class-imbalance handling. |
| **Precipitation forecasting** | One-day-ahead gradient-boosting model (chronological holdout) + PyTorch-Lightning **LSTM**. |
| **Flood-Day Outlook** | Autoregressive day-by-day walk of the forecaster, thresholded with the same rules as `Flood_Risk`, to estimate the nearest likely High-risk day. |
| **Climate Time Machine** | Interactive Plotly dashboards (Overview, Temperature, Lag, Seasonality, Extremes). |
| **Unified inference** | Raw input → cleaning → features → scaling → prediction → risk → recommendations. |

---

## 🗂️ Project Structure

```
Flood-Risk-Prediction/
├── app.py                 # Gradio application (6 tabs)
├── pipeline.py            # Resumable end-to-end training pipeline
├── requirements.txt       # Python dependencies
├── runtime.txt            # Python version (3.10.13)
├── packages.txt           # System packages (libgomp1 for OpenMP)
├── README.md              # This file
├── LICENSE                # MIT
├── .gitattributes         # Git LFS tracking (csv / joblib / ckpt / pkl)
├── .gitignore
├── data/                  # Master_TimeSeries_Data.csv, Master_IDF_Data.csv, Master_PMP_Data.csv
├── models/                # Trained artifacts (joblib) + metadata.json
├── outputs/               # Leaderboards & pipeline cache
├── figures/               # Saved EDA figures
├── dashboard/ · assets/   # Static assets
├── notebooks/             # Refactored exploratory notebook
└── src/                   # Modular package (see below)
    ├── preprocessing.py       # Load / clean / validate the three datasets
    ├── feature_engineering.py # Leakage-safe temporal / IDF / PMP features
    ├── eda.py                 # Reusable EDA figure functions
    ├── visualization.py       # Plotly dashboards + shared plotting helpers
    ├── modeling.py            # sklearn pipelines + LSTM / sequential forecasters
    ├── forecasting.py         # Forecaster training & inference
    ├── evaluation.py          # Metrics, ROC/PR curves, SHAP, leaderboards
    ├── inference.py           # Unified raw-input → risk → recommendations
    ├── deployment.py          # Model registry & metadata persistence
    └── utils.py               # Config, logging, seeds, IO helpers
```

---

## 🏗️ Architecture

```
                         ┌──────────────────────────┐
                         │        Raw Datasets       │
                         │  TimeSeries · IDF · PMP    │
                         └────────────┬──────────────┘
                                      ▼
        ┌────────────────────────────────────────────────────────┐
        │                    src/ package                          │
        │                                                          │
        │  preprocessing ─▶ feature_engineering ─▶ modeling        │
        │        │                 │                  │            │
        │        ▼                 ▼                  ▼            │
        │      eda            visualization       forecasting      │
        │        └───────────┬───────────────────────┘            │
        │                    ▼                                     │
        │               evaluation ─▶ deployment (registry)        │
        │                    │              │                      │
        │                    ▼              ▼                      │
        │                 inference ◀── models/*.joblib            │
        └────────────────────┬─────────────────────────────────────┘
                             ▼
              pipeline.py (train)      app.py (serve, Gradio)
```

### Module dependency graph

```
utils            ← (imported by every module)
preprocessing    → utils
feature_engineer → utils
visualization    → utils
eda              → utils, visualization
modeling         → utils
evaluation       → utils
forecasting      → utils, modeling, evaluation
deployment       → utils
inference        → utils, deployment, forecasting
pipeline         → preprocessing, feature_engineering, eda, modeling,
                   forecasting, evaluation, deployment, utils
app              → preprocessing, feature_engineering, eda, visualization,
                   evaluation, inference, deployment, utils
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Re)train all artifacts — resumable, staged
python pipeline.py --stage all
#   or stage-by-stage:
python pipeline.py --stage prepare
python pipeline.py --stage regression
python pipeline.py --stage classification
python pipeline.py --stage forecast --lstm
python pipeline.py --stage finalize

# 3. Launch the app
python app.py
```

The app also runs **without retraining** as long as `models/` contains the
shipped artifacts.

---

## 🧠 Models & Results

| Task | Model | Metric |
|---|---|---|
| IDF rainfall intensity | Random Forest (log target) | R² ≈ 0.96 |
| PMP | Gradient Boosting (log target) | R² ≈ 0.99 |
| Flood-risk classification | Random Forest (balanced) | ROC-AUC ≈ 0.92 |
| Precipitation forecasting (1-day-ahead) | Gradient Boosting on engineered lag/rolling features | R² ≈ 0.13 (chronological holdout) |

Class balance for flood risk is ≈ 90 % / 7 % / 3 % (Low / Moderate / High),
handled via `class_weight='balanced'` and per-sample weights (XGBoost).

**On the forecaster's R²:** daily precipitation in this dataset is
zero-inflated (~73% of days are exactly 0 mm) and weakly autocorrelated
(corr(day *t*, day *t−1*) ≈ 0.10), so a modest R² is the realistic ceiling at
1-day resolution — this is a property of the underlying climate-model output,
not a fixable modelling gap. The forecaster was previously evaluated with a
buggy split (R² ≈ 0.006: it validated on held-out *regions* rather than
held-out *time*, via `CONFIG.ts_cutoff_date`, which existed in config but was
never wired in); fixing the split and switching from a flattened 30-day
window to the already-engineered lag/rolling features raised R² to ≈ 0.13.

---

## 🔬 Methodology & Data-Leakage Prevention

- **Group-aware features:** every lag / rolling-window feature is computed
  strictly within each `(Region_ID, Scenario, Model)` group.
- **Past-only rolling stats:** rolling windows are applied to `Lag1`, never the
  current day, so a value never enters its own feature.
- **Chronological splits** for time series; stratified splits for classification.
- **Log-linearised IDF** (Sherman) relationship; **Weibull** return periods.

---

## ☁️ Deploy to Hugging Face Spaces

1. Create a new **Gradio** Space.
2. Enable **Git LFS** and push (the `.gitattributes` already tracks `*.csv`,
   `*.joblib`, `*.ckpt`).
3. Spaces installs `requirements.txt` + `packages.txt` and runs `app.py`.

```bash
git lfs install
git add .gitattributes
git add . && git commit -m "Deploy Nile Basin Flood Risk Platform"
git push
```

---

## 📚 References
- Sherman, C. W. (1931). *Frequency and intensity of excessive rainfall.*
- WMO (2009). *Manual on Estimation of Probable Maximum Precipitation (PMP).*
- IPCC AR5 — RCP4.5 / RCP8.5 scenarios.

## 📄 License
MIT — see `LICENSE`.
