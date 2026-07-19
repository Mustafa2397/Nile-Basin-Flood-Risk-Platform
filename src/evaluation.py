"""Model evaluation: metrics, diagnostic curves, explainability and leaderboards.

Provides uniform metric dictionaries for regression and classification, Plotly
diagnostic plots (confusion matrix, ROC, precision-recall), optional SHAP
explanations, and a helper to assemble a ranked comparison table across models.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_curve, precision_score, r2_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

from .utils import get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Metric dictionaries
# --------------------------------------------------------------------------- #

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return MAE, MSE, RMSE and R² for a regression prediction.

    Args:
        y_true: Ground-truth values (original scale, not log).
        y_pred: Predicted values (original scale).

    Returns:
        Dict of rounded metric values.
    """
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "MSE": round(mse, 4),
        "RMSE": round(float(np.sqrt(mse)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Return accuracy, macro precision/recall/F1 and (optional) ROC-AUC.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        y_proba: Optional predicted class probabilities for ROC-AUC.

    Returns:
        Dict of rounded metric values.
    """
    metrics = {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    if y_proba is not None:
        try:
            classes = np.unique(y_true)
            if len(classes) == 2:
                auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            metrics["ROC_AUC"] = round(float(auc), 4)
        except (ValueError, IndexError) as exc:
            logger.warning("ROC-AUC could not be computed: %s", exc)
    return metrics


# --------------------------------------------------------------------------- #
# Diagnostic plots
# --------------------------------------------------------------------------- #

def confusion_matrix_figure(y_true: np.ndarray, y_pred: np.ndarray,
                            labels: Optional[Sequence[str]] = None) -> go.Figure:
    """Return a Plotly heatmap of the confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    ticks = list(labels) if labels else [str(i) for i in range(cm.shape[0])]
    fig = go.Figure(go.Heatmap(z=cm, x=ticks, y=ticks, colorscale="Blues",
                               text=cm, texttemplate="%{text}", showscale=True))
    fig.update_layout(template="plotly_white", height=460, title="Confusion Matrix",
                      xaxis_title="Predicted", yaxis_title="Actual",
                      yaxis=dict(autorange="reversed"))
    return fig


def roc_curve_figure(y_true: np.ndarray, y_proba: np.ndarray,
                     labels: Optional[Sequence[str]] = None) -> go.Figure:
    """Return a one-vs-rest ROC curve figure for binary or multiclass tasks."""
    classes = np.unique(y_true)
    fig = go.Figure()
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"AUC={roc_auc_score(y_true, y_proba[:, 1]):.3f}"))
    else:
        y_bin = label_binarize(y_true, classes=classes)
        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            name = labels[i] if labels else f"Class {cls}"
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                     name=f"{name} (AUC={roc_auc_score(y_bin[:, i], y_proba[:, i]):.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                             line=dict(dash="dash", color="gray")))
    fig.update_layout(template="plotly_white", height=460, title="ROC Curve",
                      xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return fig


def precision_recall_figure(y_true: np.ndarray, y_proba: np.ndarray,
                            labels: Optional[Sequence[str]] = None) -> go.Figure:
    """Return a one-vs-rest precision-recall curve figure."""
    classes = np.unique(y_true)
    fig = go.Figure()
    if len(classes) == 2:
        prec, rec, _ = precision_recall_curve(y_true, y_proba[:, 1])
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name="PR"))
    else:
        y_bin = label_binarize(y_true, classes=classes)
        for i, cls in enumerate(classes):
            prec, rec, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
            name = labels[i] if labels else f"Class {cls}"
            fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=name))
    fig.update_layout(template="plotly_white", height=460, title="Precision-Recall Curve",
                      xaxis_title="Recall", yaxis_title="Precision")
    return fig


# --------------------------------------------------------------------------- #
# Explainability
# --------------------------------------------------------------------------- #

def extract_feature_importance(estimator, feature_names: List[str]
                               ) -> Optional[pd.DataFrame]:
    """Extract tree/linear feature importances if the estimator exposes them.

    Args:
        estimator: A fitted sklearn estimator (possibly the last step of a Pipeline).
        feature_names: Names aligned with the model's input features.

    Returns:
        DataFrame sorted by importance, or ``None`` if unavailable.
    """
    model = estimator.named_steps["model"] if hasattr(estimator, "named_steps") else estimator
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(np.ravel(model.coef_))
    else:
        return None
    n = min(len(feature_names), len(importances))
    return (pd.DataFrame({"feature": feature_names[:n], "importance": importances[:n]})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def compute_shap_values(estimator, X_sample: pd.DataFrame,
                        max_samples: int = 200) -> Optional[dict]:
    """Compute SHAP values for tree models, degrading gracefully.

    Args:
        estimator: Fitted tree-based estimator.
        X_sample: Feature sample to explain.
        max_samples: Cap on rows for tractability.

    Returns:
        Dict with ``feature`` and ``mean_abs_shap`` keys, or ``None`` on failure.
    """
    try:
        import shap
    except ImportError:
        logger.info("shap not installed; skipping SHAP explanation.")
        return None
    try:
        model = estimator.named_steps["model"] if hasattr(estimator, "named_steps") else estimator
        sample = X_sample.iloc[:max_samples]
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(sample)
        arr = np.abs(values).mean(axis=0) if not isinstance(values, list) \
            else np.mean([np.abs(v).mean(axis=0) for v in values], axis=0)
        return {"feature": list(sample.columns), "mean_abs_shap": np.ravel(arr).tolist()}
    except Exception as exc:  # pragma: no cover - SHAP is best-effort
        logger.warning("SHAP computation failed: %s", exc)
        return None


# --------------------------------------------------------------------------- #
# Timing & leaderboard
# --------------------------------------------------------------------------- #

def measure_inference_time(estimator, X: pd.DataFrame, repeats: int = 3) -> float:
    """Return mean per-call inference time in milliseconds over ``repeats``."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        estimator.predict(X)
        times.append((time.perf_counter() - start) * 1000.0)
    return round(float(np.mean(times)), 3)


def build_leaderboard(results: Dict[str, Dict[str, float]],
                      rank_by: str = "R2", ascending: bool = False) -> pd.DataFrame:
    """Assemble and rank a comparison table from per-model metric dicts.

    Args:
        results: Mapping ``model_name -> metrics dict``.
        rank_by: Metric column to sort on.
        ascending: Sort order (``False`` = best first for R²/accuracy).

    Returns:
        A ranked DataFrame indexed by model name.
    """
    table = pd.DataFrame(results).T
    if rank_by in table.columns:
        table = table.sort_values(rank_by, ascending=ascending)
    table.index.name = "Model"
    return table


def highlight_best(table: pd.DataFrame, rank_by: str = "R2",
                   ascending: bool = False) -> str:
    """Return the name of the best model according to ``rank_by``."""
    if table.empty or rank_by not in table.columns:
        return "n/a"
    return str(table.sort_values(rank_by, ascending=ascending).index[0])


__all__ = [
    "regression_metrics", "classification_metrics", "confusion_matrix_figure",
    "roc_curve_figure", "precision_recall_figure", "extract_feature_importance",
    "compute_shap_values", "measure_inference_time", "build_leaderboard", "highlight_best",
]
