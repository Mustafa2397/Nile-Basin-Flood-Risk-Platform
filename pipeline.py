"""Unified, resumable end-to-end training pipeline.

Runs every stage in a fixed, auditable order and persists all artifacts +
metadata so the Gradio app can load and serve them with zero training at
runtime:

    1. Configuration & reproducibility
    2. Data loading
    3. Data cleaning & validation
    4. Feature engineering            ->  stage "prepare"
    5. Exploratory data analysis      ->  stage "eda"
    6. Regression (IDF & PMP)         ->  stage "regression"
    7. Classification (flood risk)    ->  stage "classification"
    8. Forecasting (seq-XGB / LSTM)   ->  stage "forecast"
    9. Evaluation & leaderboards      ->  (within each stage)
    10. Model persistence & metadata  ->  stage "finalize"

The pipeline is *resumable*: the "prepare" stage caches the cleaned and
feature-engineered frames to ``outputs/cache`` so each later stage reloads them
quickly instead of recomputing.

Usage:
    python pipeline.py --stage all          # everything
    python pipeline.py --stage prepare      # clean + features (cached)
    python pipeline.py --stage regression
    python pipeline.py --stage classification
    python pipeline.py --stage forecast [--lstm]
    python pipeline.py --stage eda
    python pipeline.py --stage finalize
    python pipeline.py --fast               # tiny subsample, in-memory
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.deployment import ModelRegistry, save_feature_metadata
from src.evaluation import (build_leaderboard, classification_metrics,
                            highlight_best, measure_inference_time,
                            regression_metrics)
from src.feature_engineering import (CLASSIFIER_FEATURES, IDF_CAT, IDF_NUM,
                                     PMP_CAT, PMP_NUM, build_classification_dataset,
                                     build_idf_features, build_pmp_features,
                                     build_timeseries_features)
from src.forecasting import (train_lstm_forecaster,
                             train_sequential_xgb_forecaster)
from src.modeling import (build_classification_models, build_idf_regressor,
                          build_pmp_regressor)
from src.preprocessing import clean_all
from src.utils import CONFIG, get_logger, load_json, save_json, set_seed, timer

logger = get_logger("pipeline")

CACHE = Path(os.environ.get("FRP_CACHE_DIR", str(CONFIG.paths.outputs / "cache")))
CACHE.mkdir(parents=True, exist_ok=True)


def _cache_path(name: str) -> Path:
    """Return an absolute path inside the pipeline cache directory."""
    return CACHE / name


def _save_partial(name: str, payload: dict) -> None:
    """Persist a stage's partial metadata for later merging."""
    save_json(payload, _cache_path("meta_" + name + ".json"))


def _load_partial(name: str) -> dict:
    """Load a stage's partial metadata, or an empty dict if absent."""
    try:
        return load_json(_cache_path("meta_" + name + ".json"))
    except FileNotFoundError:
        return {}


def _load_features() -> pd.DataFrame:
    """Load the cached feature-engineered frame produced by ``stage_prepare``."""
    path = _cache_path("features.pkl")
    if not path.exists():
        raise FileNotFoundError("Run 'prepare' stage first (features cache missing).")
    return joblib.load(path)


def stage_prepare(nrows: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    """Load, clean, feature-engineer and cache all datasets to disk."""
    set_seed()
    with timer("clean_all"):
        datasets = clean_all(nrows=nrows)
    with timer("feature engineering"):
        features = build_timeseries_features(datasets["timeseries"])

    joblib.dump(features, _cache_path("features.pkl"))
    joblib.dump(datasets["idf"], _cache_path("idf_clean.pkl"))
    joblib.dump(datasets["pmp"], _cache_path("pmp_clean.pkl"))

    ts = datasets["timeseries"]
    clim_cols = [c for c in ["Tasmax_C", "Tasmin_C", "Tasmean_C", "Temp_Range_C"]
                 if c in ts.columns]
    climatology = {str(idx): row.round(3).to_dict()
                   for idx, row in ts.groupby("Region_ID")[clim_cols].mean().iterrows()}
    _save_partial("prepare", {
        "region_climatology": climatology,
        "regions": sorted(int(r) for r in datasets["idf"]["Region_ID"].unique()),
        "scenarios": sorted(ts["Scenario"].unique().tolist()),
        "models": sorted(ts["Model"].unique().tolist()),
    })
    logger.info("Prepare stage cached %s feature rows.", format(len(features), ","))
    return {"features": features, **datasets}


def stage_regression(registry: ModelRegistry) -> Dict[str, Dict[str, float]]:
    """Train, evaluate and persist the IDF and PMP regressors."""
    idf_clean = joblib.load(_cache_path("idf_clean.pkl"))
    pmp_clean = joblib.load(_cache_path("pmp_clean.pkl"))
    results: Dict[str, Dict[str, float]] = {}

    idf = build_idf_features(idf_clean)
    Xtr, Xte, ytr, yte = train_test_split(
        idf[IDF_NUM + IDF_CAT], idf["log_Intensity"],
        test_size=CONFIG.test_size, random_state=CONFIG.random_seed)
    with timer("fit IDF RF"):
        idf_model = build_idf_regressor(IDF_NUM, IDF_CAT).fit(Xtr, ytr)
    results["IDF Random Forest"] = regression_metrics(
        np.expm1(yte.values), np.expm1(idf_model.predict(Xte)))
    results["IDF Random Forest"]["InferMs"] = measure_inference_time(idf_model, Xte[:2000])
    registry.save("idf_regressor", idf_model)

    pmp = build_pmp_features(pmp_clean)
    Xtr, Xte, ytr, yte = train_test_split(
        pmp[PMP_NUM + PMP_CAT], pmp["log_PMP"],
        test_size=CONFIG.test_size, random_state=CONFIG.random_seed)
    with timer("fit PMP GB"):
        pmp_model = build_pmp_regressor(PMP_NUM, PMP_CAT).fit(Xtr, ytr)
    results["PMP Gradient Boosting"] = regression_metrics(
        np.expm1(yte.values), np.expm1(pmp_model.predict(Xte)))
    results["PMP Gradient Boosting"]["InferMs"] = measure_inference_time(pmp_model, Xte[:2000])
    registry.save("pmp_regressor", pmp_model)

    _save_partial("regression", results)
    build_leaderboard(results, rank_by="R2").to_csv(
        CONFIG.paths.outputs / "regression_leaderboard.csv")
    logger.info("Regression results: %s", results)
    return results


def stage_classification(registry: ModelRegistry,
                         max_rows: int = 80000) -> Dict[str, Dict[str, float]]:
    """Train flood-risk classifiers with imbalance handling; persist the best."""
    from sklearn.utils.class_weight import compute_sample_weight

    features = _load_features()
    X, y = build_classification_dataset(features)
    if len(X) > max_rows:
        X, _, y, _ = train_test_split(
            X, y, train_size=max_rows, random_state=CONFIG.random_seed, stratify=y)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=CONFIG.test_size, random_state=CONFIG.random_seed, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    results: Dict[str, Dict[str, float]] = {}
    fitted: Dict[str, object] = {}
    for name, model in build_classification_models().items():
        with timer("train " + name):
            if name == "XGBoost":
                model.fit(Xtr_s, ytr, sample_weight=compute_sample_weight("balanced", ytr))
            else:
                model.fit(Xtr_s, ytr)
        proba = model.predict_proba(Xte_s) if hasattr(model, "predict_proba") else None
        metrics = classification_metrics(yte, model.predict(Xte_s), proba)
        metrics["TrainAcc"] = round(float((model.predict(Xtr_s) == ytr).mean()), 4)
        metrics["InferMs"] = measure_inference_time(model, Xte_s[:2000])
        results[name] = metrics
        fitted[name] = model

    leaderboard = build_leaderboard(results, rank_by="F1", ascending=False)
    best = highlight_best(leaderboard, "F1", ascending=False)
    registry.save("flood_classifier", fitted[best])
    registry.save("flood_scaler", scaler)
    leaderboard.to_csv(CONFIG.paths.outputs / "classification_leaderboard.csv")
    _save_partial("classification", {"results": results, "best": best})
    logger.info("Best flood classifier: %s", best)
    return results


def stage_forecast(registry: ModelRegistry, train_lstm: bool = False,
                   max_rows_per_region: int = 4000) -> Dict[str, Dict[str, float]]:
    """Train the sequential forecaster and optionally the LSTM checkpoint."""
    features = _load_features()
    with timer("train sequential forecaster"):
        pre, model, metrics = train_sequential_xgb_forecaster(
            features, max_rows_per_region=max_rows_per_region)
    registry.save("forecast_preprocessor", pre)
    registry.save("forecast_xgb", model)

    if train_lstm:
        with timer("train LSTM forecaster"):
            train_lstm_forecaster(features)

    _save_partial("forecast", {"Sequential Forecaster": metrics})
    return {"Sequential Forecaster": metrics}


def stage_eda() -> None:
    """Generate and persist the standard EDA figure set from cached data."""
    from src.eda import run_full_eda

    datasets = {
        "timeseries": _load_features(),
        "idf": joblib.load(_cache_path("idf_clean.pkl")),
        "pmp": joblib.load(_cache_path("pmp_clean.pkl")),
    }
    run_full_eda(datasets, save=True)


def stage_finalize(registry: ModelRegistry) -> dict:
    """Merge all partial metadata into the canonical metadata document."""
    prepare = _load_partial("prepare")
    metadata = {
        "regression": _load_partial("regression"),
        "classification": _load_partial("classification"),
        "forecasting": _load_partial("forecast"),
        "region_climatology": prepare.get("region_climatology", {}),
        "regions": prepare.get("regions", []),
        "scenarios": prepare.get("scenarios", []),
        "models": prepare.get("models", []),
        **save_feature_metadata({
            "idf": IDF_NUM + IDF_CAT,
            "pmp": PMP_NUM + PMP_CAT,
            "classifier": CLASSIFIER_FEATURES,
        }),
        "artifacts_present": registry.summary(),
    }
    registry.write_metadata(metadata)
    logger.info("Finalised metadata. Artifacts: %s", registry.summary())
    return metadata


def run(fast: bool = False, train_lstm: bool = False) -> dict:
    """Run every stage in order (single-shot). Used for CI / quick runs."""
    registry = ModelRegistry()
    stage_prepare(nrows=60000 if fast else None)
    stage_regression(registry)
    stage_classification(registry, max_rows=40000 if fast else 80000)
    stage_forecast(registry, train_lstm=train_lstm,
                   max_rows_per_region=1500 if fast else 4000)
    if not fast:
        try:
            stage_eda()
        except Exception as exc:  # EDA is non-critical
            logger.warning("EDA stage skipped: %s", exc)
    return stage_finalize(registry)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flood-risk training pipeline")
    parser.add_argument("--stage", default="all",
                        choices=["all", "prepare", "regression", "classification",
                                 "forecast", "eda", "finalize"],
                        help="Which stage to run.")
    parser.add_argument("--fast", action="store_true", help="Tiny in-memory run.")
    parser.add_argument("--lstm", action="store_true", help="Also train the LSTM.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point dispatching to the requested stage."""
    args = _parse_args()
    registry = ModelRegistry()
    if args.fast or args.stage == "all":
        run(fast=args.fast, train_lstm=args.lstm)
    elif args.stage == "prepare":
        stage_prepare()
    elif args.stage == "regression":
        stage_regression(registry)
    elif args.stage == "classification":
        stage_classification(registry)
    elif args.stage == "forecast":
        stage_forecast(registry, train_lstm=args.lstm)
    elif args.stage == "eda":
        stage_eda()
    elif args.stage == "finalize":
        stage_finalize(registry)


if __name__ == "__main__":
    main()
