"""Tests for the evaluator module."""

import numpy as np
import pytest

from src.models.evaluator import (
    compute_gini,
    compute_ks_statistic,
    compute_roc_auc,
)


@pytest.fixture
def perfect_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Perfect predictions: AUC = 1.0."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    return y_true, y_prob


@pytest.fixture
def random_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Random-ish predictions."""
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 50 + [1] * 50)
    y_prob = rng.uniform(0, 1, size=100)
    return y_true, y_prob


def test_gini_from_auc(perfect_predictions: tuple) -> None:
    """Assert ``gini == 2 * auc - 1`` within tolerance."""
    y_true, y_prob = perfect_predictions
    auc = compute_roc_auc(y_true, y_prob)
    gini = compute_gini(y_true, y_prob)
    assert abs(gini - (2 * auc - 1)) < 1e-6


def test_ks_bounds(perfect_predictions: tuple) -> None:
    """Assert KS statistic is between 0 and 1."""
    y_true, y_prob = perfect_predictions
    ks = compute_ks_statistic(y_true, y_prob)
    assert 0.0 <= ks <= 1.0, f"KS statistic out of bounds: {ks}"


def test_roc_auc_range(perfect_predictions: tuple) -> None:
    """Assert AUC is between 0.5 and 1.0 on a valid model."""
    y_true, y_prob = perfect_predictions
    auc = compute_roc_auc(y_true, y_prob)
    assert 0.5 <= auc <= 1.0, f"AUC out of range: {auc}"
