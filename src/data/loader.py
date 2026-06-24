"""
Data loader for the German Credit Dataset (UCI Machine Learning Repository).

Fetches the dataset via ``ucimlrepo``, recodes the target variable,
and persists a local CSV copy for reproducibility.
"""

import logging
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RAW_DATA_PATH: Path = Path("data/raw/german_credit.csv")
UCI_REPO_ID: int = 144  # German Credit dataset


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_data(save_path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Fetch the German Credit Dataset from UCI and return a cleaned DataFrame.

    The target column is renamed to ``default`` and recoded:
    - ``2`` (bad credit) → ``1`` (default)
    - ``1`` (good credit) → ``0`` (no default)

    Parameters
    ----------
    save_path : Path | str, optional
        Local path where the raw CSV is cached. Defaults to
        ``data/raw/german_credit.csv``.

    Returns
    -------
    pd.DataFrame
        Combined feature + target DataFrame with 1,000 rows and 21 columns
        (20 features + 1 target).

    Raises
    ------
    RuntimeError
        If the dataset cannot be fetched from UCI.
    """
    save_path = Path(save_path)

    # Return cached copy if available
    if save_path.exists():
        logger.info("Loading cached dataset from %s", save_path)
        return pd.read_csv(save_path)

    logger.info("Fetching German Credit Dataset (UCI id=%d)…", UCI_REPO_ID)
    try:
        repo = fetch_ucirepo(id=UCI_REPO_ID)
        df = pd.concat([repo.data.features, repo.data.targets], axis=1)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to fetch German Credit dataset from UCI: {exc}"
        ) from exc

    # Identify and recode the target column
    target_col = _find_target_column(df)
    df = df.rename(columns={target_col: "default"})
    df["default"] = df["default"].map({1: 0, 2: 1}).astype(int)

    # Cache to disk
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info("Dataset saved to %s", save_path)

    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_target_column(df: pd.DataFrame) -> str:
    """Identify the target column in the raw UCI DataFrame.

    The German Credit dataset from UCI has a single target column
    (typically named ``class`` or ``target``). This helper finds it
    by checking for a binary column with values {1, 2}.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from ``fetch_ucirepo``.

    Returns
    -------
    str
        Name of the target column.

    Raises
    ------
    ValueError
        If no suitable target column is found.
    """
    for col in df.columns:
        unique_vals = set(df[col].dropna().unique())
        if unique_vals <= {1, 2} and len(unique_vals) == 2:
            return col
    raise ValueError(
        "Could not identify the target column in the German Credit dataset. "
        f"Columns found: {list(df.columns)}"
    )
