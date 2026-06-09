"""eda.py
--------
Exploratory Data Analysis helpers.

The module provides:
* `summary_statistics(df)` – basic descriptive stats for numeric columns.
* `missing_report(df)` – counts and percentages of missing values.
* `categorical_frequency(df, column, top_n=10)` – value counts for a categorical column.
* `plot_histograms(df, columns=None, bins=30, figsize=(12,8))` – Matplotlib histograms.
* `plot_correlation_heatmap(df, figsize=(10,8))` – Seaborn heatmap of Pearson correlations.

All functions return Matplotlib ``Figure`` objects so that you can either ``show``
the plot interactively or ``savefig`` it from the caller.
"""

from __future__ import annotations

import pathlib
from typing import List, Tuple

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for numeric columns.

    Parameters
    ----------
    df: pandas.DataFrame
        The dataset.

    Returns
    -------
    pandas.DataFrame
        ``df.describe().transpose()`` limited to numeric columns.
    """
    numeric = df.select_dtypes(include=["number"])
    if numeric.empty:
        raise ValueError("No numeric columns found for summary statistics.")
    return numeric.describe().transpose()


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Report missing values per column (count and percent)."""
    total = len(df)
    missing_cnt = df.isnull().sum()
    missing_pct = (missing_cnt / total * 100).round(2)
    report = pd.DataFrame({"missing": missing_cnt, "percent": missing_pct})
    return report[report["missing"] > 0]


def categorical_frequency(df: pd.DataFrame, column: str, top_n: int = 10) -> pd.Series:
    """Return the most frequent values for a categorical column.

    Parameters
    ----------
    column: str
        Column name.
    top_n: int, default 10
        Number of top categories to return.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not present in the DataFrame.")
    return df[column].value_counts().head(top_n)


def plot_histograms(df: pd.DataFrame, columns: List[str] | None = None, bins: int = 30, figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """Create histograms for numeric columns.

    Returns a Matplotlib Figure containing one subplot per column.
    """
    numeric = df.select_dtypes(include=["number"])
    if columns is None:
        cols = numeric.columns.tolist()
    else:
        missing = set(columns) - set(df.columns)
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        cols = columns

    n = len(cols)
    cols_per_row = 3
    rows = (n + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(rows, cols_per_row, figsize=figsize)
    axes = axes.flatten() if n > 1 else [axes]
    for ax, col in zip(axes, cols):
        ax.hist(df[col].dropna(), bins=bins, color="steelblue", edgecolor="white")
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("Count")
    # Hide any unused subplots
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle("Numeric Histograms")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """Plot a heatmap of Pearson correlation coefficients for numeric columns."""
    numeric = df.select_dtypes(include=["number"]).corr()
    if numeric.empty:
        raise ValueError("No numeric columns to compute correlation.")
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(numeric, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, linewidths=0.5)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return fig
