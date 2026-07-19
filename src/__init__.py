"""Nile Basin Flood Risk Prediction & Climate Intelligence Platform.

A modular, production-oriented package that consolidates the original research
notebooks into reusable components:

    preprocessing        -> load, clean and validate the raw datasets
    feature_engineering  -> leakage-safe temporal / IDF / PMP features
    eda                  -> reusable exploratory-analysis figures
    visualization        -> Plotly dashboards and shared plotting helpers
    modeling             -> sklearn pipelines + LSTM / sequential-XGB forecasters
    forecasting          -> forecaster training and inference
    evaluation           -> metrics, diagnostic curves, SHAP, leaderboards
    inference            -> unified raw-input -> risk -> recommendations flow
    deployment           -> model registry & metadata persistence
    utils                -> configuration, logging, seeds, IO helpers
"""
from __future__ import annotations

from .utils import CONFIG, get_logger, set_seed

__version__ = CONFIG.model_version

__all__ = ["CONFIG", "get_logger", "set_seed", "__version__"]
