"""Tests for the preprocessor module."""

import pandas as pd
import pytest

from src.data.loader import load_data
from src.data.preprocessor import build_preprocessor, split_data


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Load the full dataset once for all tests in this module."""
    return load_data()


def test_split_sizes(sample_df: pd.DataFrame) -> None:
    """Assert train/test sizes match expected ratio."""
    X_train, X_test, y_train, y_test = split_data(
        sample_df, test_size=0.2, random_state=42
    )
    total = len(X_train) + len(X_test)
    assert total == 1000
    assert len(X_test) == 200, f"Expected 200 test samples, got {len(X_test)}"
    assert len(X_train) == 800, f"Expected 800 train samples, got {len(X_train)}"


def test_preprocessor_output_shape(sample_df: pd.DataFrame) -> None:
    """Assert output shape is consistent after transform."""
    X_train, X_test, y_train, y_test = split_data(sample_df)
    preprocessor = build_preprocessor(X_train)
    X_transformed = preprocessor.fit_transform(X_train)
    assert X_transformed.shape[0] == len(X_train)
    assert X_transformed.shape[1] == len(X_train.columns)
