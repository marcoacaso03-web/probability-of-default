"""
SHAP explainability for the Probability of Default model.

Provides global (beeswarm/summary) and local (waterfall) explanations
using ``shap.LinearExplainer`` on the fitted Logistic Regression.
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_shap_summary(
    pipeline: Pipeline,
    X_test,
    save_path: Path | str,
) -> np.ndarray:
    """Generate and save a SHAP beeswarm (summary) plot.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline with ``preprocessor`` and ``model`` steps.
    X_test : pd.DataFrame
        Test features (raw, not transformed).
    save_path : Path | str
        Destination path for the PNG file.

    Returns
    -------
    np.ndarray
        SHAP values array.
    """
    save_path = Path(save_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    # Handle CalibratedClassifierCV — extract the base estimator
    if hasattr(model, "estimator"):
        lr_model = model.estimator
    elif hasattr(model, "calibrated_classifiers_"):
        lr_model = model.calibrated_classifiers_[0].estimator
    else:
        lr_model = model

    X_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.LinearExplainer(lr_model, X_transformed)
    shap_values = explainer.shap_values(X_transformed)

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        show=False,
    )
    plt.title("SHAP Summary — Global Feature Importance")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("SHAP summary plot saved to %s", save_path)

    return shap_values


def plot_shap_waterfall(
    pipeline: Pipeline,
    X_test,
    index: int = 0,
    save_path: Path | str = "outputs/plots/shap_waterfall.png",
) -> None:
    """Generate and save a SHAP waterfall plot for a single customer.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline.
    X_test : pd.DataFrame
        Test features (raw).
    index : int, default 0
        Row index of the customer to explain.
    save_path : Path | str
        Destination path for the PNG file.
    """
    save_path = Path(save_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    if hasattr(model, "estimator"):
        lr_model = model.estimator
    elif hasattr(model, "calibrated_classifiers_"):
        lr_model = model.calibrated_classifiers_[0].estimator
    else:
        lr_model = model

    X_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.LinearExplainer(lr_model, X_transformed)
    shap_values = explainer(X_transformed)

    # For binary classification, shap_values may be a list
    if isinstance(shap_values, list):
        sv = shap_values[1][index]
    else:
        sv = shap_values[index]

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(sv, show=False)
    plt.title(f"SHAP Waterfall — Customer #{index}")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("SHAP waterfall plot saved to %s", save_path)
