"""
Evaluator for the Probability of Default model.

Computes standard credit-risk metrics (ROC-AUC, KS statistic, Gini, F1),
generates plots (ROC curve, confusion matrix), and persists results.
"""

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute the Area Under the ROC Curve.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities of the positive class.

    Returns
    -------
    float
        ROC-AUC score.
    """
    return float(roc_auc_score(y_true, y_prob))


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute the Kolmogorov-Smirnov statistic.

    Measures the maximum separation between the CDF of predicted
    probabilities for defaulters vs non-defaulters.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities.

    Returns
    -------
    float
        KS statistic (between 0 and 1).
    """
    prob_default = y_prob[y_true == 1]
    prob_no_default = y_prob[y_true == 0]
    ks_result = ks_2samp(prob_default, prob_no_default)
    return float(ks_result.statistic)


def compute_gini(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute the Gini coefficient.

    Gini = 2 × AUC − 1

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities.

    Returns
    -------
    float
        Gini coefficient.
    """
    return float(2 * compute_roc_auc(y_true, y_prob) - 1)


def compute_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    """Compute a full classification report.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_pred : np.ndarray
        Predicted binary labels.

    Returns
    -------
    dict
        Classification report as a dictionary.
    """
    return classification_report(y_true, y_pred, output_dict=True)


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Path | str,
) -> None:
    """Plot and save the ROC curve.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities.
    save_path : Path | str
        Destination path for the PNG file.
    """
    save_path = Path(save_path)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = compute_roc_auc(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Probability of Default Model")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("ROC curve saved to %s", save_path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path | str,
) -> None:
    """Plot and save the confusion matrix.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_pred : np.ndarray
        Predicted binary labels.
    save_path : Path | str
        Destination path for the PNG file.
    """
    save_path = Path(save_path)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Default", "Default"],
        yticklabels=["No Default", "Default"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Probability of Default Model")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved to %s", save_path)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_metrics_json(
    metrics_dict: dict,
    path: Path | str,
) -> None:
    """Save evaluation metrics to a JSON file.

    Parameters
    ----------
    metrics_dict : dict
        Dictionary of metric names → values.
    path : Path | str
        Destination path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics_dict, f, indent=2, default=str)
    logger.info("Metrics saved to %s", path)


# ---------------------------------------------------------------------------
# Full evaluation runner
# ---------------------------------------------------------------------------

def run_full_evaluation(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path | str = "outputs",
) -> dict:
    """Run the complete evaluation suite.

    Computes all metrics, generates plots, saves reports, and prints
    a summary table to stdout.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline with ``predict`` and ``predict_proba``.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        True test labels.
    output_dir : Path | str, optional
        Base output directory.

    Returns
    -------
    dict
        Dictionary with all computed metrics.
    """
    import pandas as pd  # local import to avoid circular deps

    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    reports_dir = output_dir / "reports"

    # Predictions
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    # Metrics
    auc = compute_roc_auc(y_test, y_prob)
    ks = compute_ks_statistic(y_test.values, y_prob)
    gini = compute_gini(y_test.values, y_prob)
    f1 = float(f1_score(y_test, y_pred))
    cls_report = compute_classification_report(y_test.values, y_pred)

    metrics = {
        "roc_auc": round(auc, 4),
        "ks_statistic": round(ks, 4),
        "gini": round(gini, 4),
        "f1_score": round(f1, 4),
        "classification_report": cls_report,
    }

    # Plots
    plot_roc_curve(y_test.values, y_prob, plots_dir / "roc_curve.png")
    plot_confusion_matrix(y_test.values, y_pred, plots_dir / "confusion_matrix.png")

    # Reports
    save_metrics_json(metrics, reports_dir / "metrics.json")

    # Print summary
    print()
    print("=" * 60)
    print("  PROBABILITY OF DEFAULT — MODEL EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  ROC-AUC Score   :  {auc:.3f}")
    print(f"  KS Statistic    :  {ks:.3f}")
    print(f"  Gini Coefficient:  {gini:.3f}")
    print(f"  F1 Score        :  {f1:.3f}")
    print("=" * 60)
    print(f"  Model saved to: {output_dir / 'models' / 'pd_model.pkl'}")
    print(f"  Plots saved to: {plots_dir}")
    print(f"  Report saved to: {reports_dir / 'metrics.json'}")
    print("=" * 60)

    return metrics
