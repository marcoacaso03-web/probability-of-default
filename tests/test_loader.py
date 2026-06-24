"""Tests for the data loader module."""

import pandas as pd
import pytest

from src.data.loader import load_data


def test_load_data_shape() -> None:
    """Assert DataFrame has 1000 rows and 21 columns."""
    df = load_data()
    assert df.shape == (1000, 21), f"Expected (1000, 21), got {df.shape}"


def test_target_encoding() -> None:
    """Assert ``default`` column contains only 0 and 1."""
    df = load_data()
    unique_vals = set(df["default"].unique())
    assert unique_vals <= {0, 1}, f"Unexpected target values: {unique_vals}"


def test_no_nulls() -> None:
    """Assert no null values in loaded data."""
    df = load_data()
    assert not df.isnull().any().any(), "DataFrame contains null values"
