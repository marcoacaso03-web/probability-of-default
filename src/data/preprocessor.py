"""
Preprocessor for the German Credit Dataset.

Handles encoding of categorical features, scaling of numerical features,
and train/test splitting via scikit-learn ``ColumnTransformer`` + ``Pipeline``.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """Build a ``ColumnTransformer`` that encodes and scales the dataset.

    - Categorical columns (``object`` dtype) → ``OrdinalEncoder``
      with ``handle_unknown='use_encoded_value'`` and ``unknown_value=-1``.
    - Numerical columns → ``StandardScaler``.

    Parameters
    ----------
    df : pd.DataFrame
        Raw feature DataFrame (target column excluded).

    Returns
    -------
    ColumnTransformer
        Fitted-ready transformer (call ``.fit_transform()`` on data).
    """
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    logger.info(
        "Categorical columns (%d): %s", len(categorical_cols), categorical_cols
    )
    logger.info(
        "Numerical columns (%d): %s", len(numerical_cols), numerical_cols
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                categorical_cols,
            ),
            ("num", StandardScaler(), numerical_cols),
        ],
        remainder="drop",
    )

    return preprocessor


def split_data(
    df: pd.DataFrame,
    target_col: str = "default",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the dataset into train and test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Full DataFrame including the target column.
    target_col : str, default ``"default"``
        Name of the target column.
    test_size : float, default 0.2
        Fraction of data reserved for testing.
    random_state : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        ``(X_train, X_test, y_train, y_test)``
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(
        "Train size: %d | Test size: %d", len(X_train), len(X_test)
    )
    return X_train, X_test, y_train, y_test
