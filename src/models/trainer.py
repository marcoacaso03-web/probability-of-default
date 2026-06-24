"""
Trainer for the Probability of Default model.

Builds a scikit-learn Pipeline (preprocessor → Logistic Regression),
wraps it in ``CalibratedClassifierCV`` for Platt scaling, and handles
model serialization via ``joblib``.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH: Path = Path("outputs/models/pd_model.pkl")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    """Create an unfitted scikit-learn Pipeline.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Typically the output of ``build_preprocessor()``.

    Returns
    -------
    Pipeline
        Pipeline with steps ``preprocessor`` → ``model``.
    """
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    return pipeline


def train(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit the pipeline and wrap it with Platt scaling calibration.

    Parameters
    ----------
    pipeline : Pipeline
        Unfitted pipeline from ``build_pipeline()``.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.

    Returns
    -------
    Pipeline
        Fitted pipeline (with calibrated model step).
    """
    logger.info("Fitting base pipeline…")
    pipeline.fit(X_train, y_train)

    # Extract the fitted LogisticRegression for calibration
    base_model = pipeline.named_steps["model"]
    fitted_preprocessor = pipeline.named_steps["preprocessor"]

    # Transform training data for the calibrator
    X_train_transformed = fitted_preprocessor.transform(X_train)

    logger.info("Calibrating probabilities with Platt scaling (cv=5)…")
    calibrated = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=5,
    )
    calibrated.fit(X_train_transformed, y_train)

    # Replace the model step with the calibrated version
    # We store the preprocessor + calibrated model in a new pipeline-like object
    # For simplicity, we wrap both in a Pipeline with a passthrough preprocessor
    calibrated_pipeline = Pipeline(
        steps=[
            ("preprocessor", fitted_preprocessor),
            ("model", calibrated),
        ]
    )

    logger.info("Training complete.")
    return calibrated_pipeline


def save_model(pipeline: Pipeline, path: Path | str = DEFAULT_MODEL_PATH) -> None:
    """Serialize the fitted pipeline to disk with ``joblib``.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline.
    path : Path | str, optional
        Destination path. Defaults to ``outputs/models/pd_model.pkl``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Model saved to %s", path)


def load_model(path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a serialized pipeline from disk.

    Parameters
    ----------
    path : Path | str, optional
        Path to the ``.pkl`` file.

    Returns
    -------
    Pipeline
        Fitted pipeline ready for prediction.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    pipeline = joblib.load(path)
    logger.info("Model loaded from %s", path)
    return pipeline
