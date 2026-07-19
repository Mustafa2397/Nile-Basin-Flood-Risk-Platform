"""Model definitions and training pipelines.

Contains three model families, each built with leakage-safe sklearn
``Pipeline`` + ``ColumnTransformer`` where applicable:

* **Regression** — IDF rainfall-intensity & PMP prediction (log-target).
* **Classification** — multi-class flood-risk with imbalance handling.
* **Forecasting** — a PyTorch-Lightning bidirectional LSTM and a sequential
  (windowed) gradient-boosted regressor for daily precipitation.

Torch is imported lazily: the sklearn models work even in a torch-free
environment, and torch is only required when the DL forecaster is used.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier

from .utils import CONFIG, get_logger

logger = get_logger(__name__)

try:  # optional heavy dependency
    import torch
    from torch import nn
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False


def make_preprocessor(num_feats: List[str], cat_feats: List[str]) -> ColumnTransformer:
    """Build a ColumnTransformer: passthrough numerics, one-hot categoricals.

    Args:
        num_feats: Numeric feature names (passed through unchanged).
        cat_feats: Categorical feature names (one-hot encoded).

    Returns:
        A configured :class:`~sklearn.compose.ColumnTransformer`.
    """
    return ColumnTransformer([
        ("num", "passthrough", num_feats),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feats),
    ])


def build_regression_models(num_feats: List[str], cat_feats: List[str]) -> Dict[str, Pipeline]:
    """Return the standard suite of regression pipelines.

    Args:
        num_feats: Numeric feature names.
        cat_feats: Categorical feature names.

    Returns:
        Mapping of model name -> untrained sklearn ``Pipeline``.
    """
    pre = make_preprocessor(num_feats, cat_feats)
    return {
        "Linear Regression": Pipeline([("pre", pre), ("model", LinearRegression())]),
        "Polynomial (deg=2)": Pipeline([
            ("pre", pre),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LinearRegression()),
        ]),
        "Random Forest": Pipeline([
            ("pre", pre),
            ("model", RandomForestRegressor(
                n_estimators=300, random_state=CONFIG.random_seed, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("pre", pre),
            ("model", GradientBoostingRegressor(random_state=CONFIG.random_seed)),
        ]),
    }


def build_idf_regressor(num_feats: List[str], cat_feats: List[str],
                        n_estimators: int = 200) -> Pipeline:
    """Return a strong, ready-to-fit Random Forest pipeline for IDF regression.

    Uses well-chosen fixed hyperparameters so training is fast and
    deterministic. For exhaustive search use
    :func:`tune_random_forest_regressor` in a compute-rich environment.
    """
    return Pipeline([
        ("pre", make_preprocessor(num_feats, cat_feats)),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators, max_depth=22, min_samples_leaf=3,
            random_state=CONFIG.random_seed, n_jobs=-1)),
    ])


def build_pmp_regressor(num_feats: List[str], cat_feats: List[str]) -> Pipeline:
    """Return a ready-to-fit Gradient Boosting pipeline for PMP regression."""
    return Pipeline([
        ("pre", make_preprocessor(num_feats, cat_feats)),
        ("model", GradientBoostingRegressor(
            n_estimators=400, max_depth=3, learning_rate=0.1,
            random_state=CONFIG.random_seed)),
    ])


def tune_random_forest_regressor(num_feats: List[str], cat_feats: List[str],
                                 X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Grid-search a Random Forest regressor and return the best estimator."""
    from sklearn.model_selection import GridSearchCV

    pipe = Pipeline([("pre", make_preprocessor(num_feats, cat_feats)),
                     ("model", RandomForestRegressor(random_state=CONFIG.random_seed,
                                                     n_jobs=-1))])
    grid = {
        "model__n_estimators": [200, 300],
        "model__max_depth": [None, 20],
        "model__min_samples_leaf": [1, 2],
    }
    search = GridSearchCV(pipe, grid, cv=CONFIG.cv_folds, scoring="r2", n_jobs=-1)
    search.fit(X_train, y_train)
    logger.info("Best RF regressor params: %s", search.best_params_)
    return search.best_estimator_


def tune_gradient_boosting_regressor(num_feats: List[str], cat_feats: List[str],
                                     X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Grid-search a Gradient Boosting regressor and return the best estimator."""
    from sklearn.model_selection import GridSearchCV

    pipe = Pipeline([("pre", make_preprocessor(num_feats, cat_feats)),
                     ("model", GradientBoostingRegressor(random_state=CONFIG.random_seed))])
    grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [2, 3],
        "model__learning_rate": [0.05, 0.1],
    }
    search = GridSearchCV(pipe, grid, cv=CONFIG.cv_folds, scoring="r2", n_jobs=-1)
    search.fit(X_train, y_train)
    logger.info("Best GB regressor params: %s", search.best_params_)
    return search.best_estimator_


def build_classification_models() -> Dict[str, object]:
    """Return the flood-risk classifiers with class-imbalance handling.

    ``class_weight='balanced'`` is used for the sklearn models; XGBoost receives
    per-sample weights at fit time (handled by the pipeline).

    Returns:
        Mapping of model name -> untrained estimator.
    """
    seed = CONFIG.random_seed
    models: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, random_state=seed, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=15, random_state=seed,
            class_weight="balanced", n_jobs=-1),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            max_depth=5, n_estimators=200, learning_rate=0.1,
            random_state=seed, eval_metric="mlogloss", n_jobs=-1)
    except ImportError:  # pragma: no cover
        logger.warning("xgboost not installed; skipping XGBoost classifier.")
    return models


if _TORCH_AVAILABLE:

    class LSTMRegressor(nn.Module):
        """Bidirectional LSTM regressor for daily precipitation forecasting."""

        def __init__(self, input_size: int, hidden_size: int = 64,
                     num_layers: int = 2, dropout: float = 0.2,
                     bidirectional: bool = True) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size, hidden_size, num_layers, batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=bidirectional)
            self.head = nn.Linear(hidden_size * (2 if bidirectional else 1), 1)

        def forward(self, x):
            """Return the prediction for the final timestep of each sequence."""
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    def build_lightning_module(input_size: int):
        """Construct a ``LightningModule`` wrapping :class:`LSTMRegressor`.

        Args:
            input_size: Number of input features per timestep.

        Returns:
            A configured ``lightning.LightningModule`` instance.
        """
        import lightning as L
        from sklearn.metrics import r2_score

        cfg = CONFIG

        class LSTMLightning(L.LightningModule):
            """Training/validation wrapper with MSE loss and R2 logging."""

            def __init__(self) -> None:
                super().__init__()
                self.model = LSTMRegressor(
                    input_size, cfg.lstm_hidden_size, cfg.lstm_num_layers,
                    cfg.lstm_dropout, cfg.lstm_bidirectional)
                self.criterion = nn.MSELoss()
                self.lr = cfg.lstm_lr

            def forward(self, x):
                return self.model(x)

            def _step(self, batch, stage: str):
                features, target = batch
                output = self(features).squeeze(-1)
                loss = self.criterion(output, target)
                self.log(stage + "_loss", loss, on_epoch=True, prog_bar=True)
                if output.numel() > 1:
                    self.log(stage + "_r2",
                             float(r2_score(target.detach().cpu(), output.detach().cpu())),
                             on_epoch=True, prog_bar=True)
                return loss

            def training_step(self, batch, _):
                return self._step(batch, "train")

            def validation_step(self, batch, _):
                return self._step(batch, "val")

            def configure_optimizers(self):
                return torch.optim.Adam(self.parameters(), lr=self.lr)

        return LSTMLightning()

    class SequenceDataset(torch.utils.data.Dataset):
        """Sliding-window dataset yielding ``(sequence, next_target)`` pairs."""

        def __init__(self, features: np.ndarray, targets: np.ndarray,
                     sequence_length: int = 30) -> None:
            self.features = torch.tensor(features, dtype=torch.float32)
            self.targets = torch.tensor(targets, dtype=torch.float32)
            self.sequence_length = sequence_length

        def __len__(self) -> int:
            return max(0, len(self.features) - self.sequence_length)

        def __getitem__(self, idx: int):
            x = self.features[idx: idx + self.sequence_length]
            y = self.targets[idx + self.sequence_length]
            return x, y

else:  # pragma: no cover - torch missing
    LSTMRegressor = None  # type: ignore

    def build_lightning_module(input_size: int):  # type: ignore
        """Raise a helpful error when torch/lightning are unavailable."""
        raise ImportError("PyTorch/Lightning are required for the LSTM forecaster.")


def make_sequences(features: np.ndarray, targets: np.ndarray,
                   seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten sliding windows into a tabular matrix for tree models.

    Args:
        features: 2D array ``(timesteps, n_features)``.
        targets: 1D target array aligned with ``features``.
        seq_len: Window length.

    Returns:
        ``(X, y)`` where each row of ``X`` is a flattened window and ``y`` is
        the value immediately following that window.
    """
    xs, ys = [], []
    for i in range(len(features) - seq_len):
        xs.append(features[i: i + seq_len].flatten())
        ys.append(targets[i + seq_len])
    return np.asarray(xs), np.asarray(ys)


def build_sequential_xgb() -> object:
    """Return a gradient-boosted regressor for windowed forecasting.

    Prefers XGBoost when available (production default) and transparently falls
    back to sklearn's :class:`HistGradientBoostingRegressor` so training never
    hard-fails on environments without xgboost.

    Returns:
        An unfitted regressor exposing the sklearn ``fit``/``predict`` API.
    """
    try:
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            random_state=CONFIG.random_seed, n_jobs=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        logger.warning("xgboost unavailable; using HistGradientBoostingRegressor.")
        return HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=6,
            l2_regularization=1.0, random_state=CONFIG.random_seed)


__all__ = [
    "make_preprocessor", "build_regression_models", "build_idf_regressor",
    "build_pmp_regressor", "tune_random_forest_regressor",
    "tune_gradient_boosting_regressor", "build_classification_models",
    "LSTMRegressor", "build_lightning_module", "make_sequences", "build_sequential_xgb",
]
