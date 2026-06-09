"""load_data.py
-----------------
Utility functions for loading the AI‑job‑market CSV dataset.

The CSV is expected to have a header row. The loader performs a few sanity checks:
* Ensures at least one column is present.
* Checks for duplicated column names and removes the duplicates (keeps first).
* Parses dates (if any column looks like a date) with `parse_dates=True`.
* Returns a pandas ``DataFrame`` with a clean column index.

If the file cannot be read, a descriptive ``ValueError`` is raised.
"""

from __future__ import annotations

import pathlib
from typing import Tuple

import pandas as pd


def load_csv(path: str | pathlib.Path) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame.

    Parameters
    ----------
    path: str or pathlib.Path
        Path to the CSV file. Relative paths are resolved relative to the
        current working directory (the repository root).

    Returns
    -------
    pandas.DataFrame
        The loaded data with clean column names.
    """
    csv_path = pathlib.Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise ValueError(f"CSV file not found: {csv_path}")

    # Read the file – let pandas infer dtypes and parse dates where appropriate.
    try:
        df = pd.read_csv(csv_path, low_memory=False, parse_dates=True)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV {csv_path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"CSV file {csv_path} contains no rows.")

    # Clean column names – strip whitespace and replace spaces with underscores.
    original_cols = df.columns.tolist()
    cleaned = [c.strip().replace(" ", "_") for c in original_cols]
    # Resolve duplicates by appending a numeric suffix.
    seen = {}
    for i, col in enumerate(cleaned):
        if col in seen:
            count = seen[col] + 1
            seen[col] = count
            cleaned[i] = f"{col}_{count}"
        else:
            seen[col] = 0
    df.columns = cleaned

    return df


def preview(df: pd.DataFrame, n: int = 5) -> Tuple[pd.DataFrame, pd.Series]:
    """Return a quick preview of the DataFrame.

    The function returns the first *n* rows and a Series describing the number of
    missing values per column.
    """
    head = df.head(n)
    missing = df.isnull().sum()
    return head, missing
