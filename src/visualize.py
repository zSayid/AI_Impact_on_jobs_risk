"""visualize.py
------------
Convenient wrappers around Plotly for interactive visualisations of the AI‑job‑market data.

The functions below accept a DataFrame and return a Plotly ``Figure`` object that can be displayed in a notebook or saved to HTML.
"""

from __future__ import annotations

import pathlib
from typing import List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def line_over_time(df: pd.DataFrame, time_col: str, metric_cols: List[str], title: str = "Trend Over Time") -> go.Figure:
    """Plot one or more metrics as lines over a time dimension.

    Parameters
    ----------
    df: pd.DataFrame
        Input data.
    time_col: str
        Column containing the temporal information (must be convertible to ``datetime``).
    metric_cols: list of str
        Columns to plot on the y‑axis.
    title: str, optional
        Plot title.
    """
    if time_col not in df.columns:
        raise KeyError(f"Time column '{time_col}' not found.")
    missing = set(metric_cols) - set(df.columns)
    if missing:
        raise KeyError(f"Metric columns not found: {missing}")
    # Ensure time column is datetime
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    fig = go.Figure()
    for col in metric_cols:
        fig.add_trace(go.Scatter(x=df[time_col], y=df[col], mode="lines+markers", name=col))
    fig.update_layout(title=title, xaxis_title=time_col, yaxis_title="Value", template="plotly_white")
    return fig


def bar_by_category(df: pd.DataFrame, category_col: str, value_col: str, agg_func: str = "sum", title: str = "Bar by Category") -> go.Figure:
    """Aggregate ``value_col`` per ``category_col`` and plot a bar chart.

    Parameters
    ----------
    agg_func: str, one of "sum", "mean", "count".
    """
    if category_col not in df.columns:
        raise KeyError(f"Category column '{category_col}' not found.")
    if value_col not in df.columns:
        raise KeyError(f"Value column '{value_col}' not found.")
    if agg_func == "sum":
        agg_df = df.groupby(category_col)[value_col].sum().reset_index()
    elif agg_func == "mean":
        agg_df = df.groupby(category_col)[value_col].mean().reset_index()
    elif agg_func == "count":
        agg_df = df.groupby(category_col)[value_col].count().reset_index().rename(columns={value_col: "count"})
        value_col = "count"
    else:
        raise ValueError("agg_func must be 'sum', 'mean', or 'count'")
    fig = px.bar(agg_df, x=category_col, y=value_col, title=title, text_auto=True)
    fig.update_layout(template="plotly_white")
    return fig


def scatter_matrix(df: pd.DataFrame, dimensions: List[str] = None, title: str = "Scatter Matrix") -> go.Figure:
    """Create a Plotly scatter matrix (pairwise relationships) for selected dimensions.
    """
    if dimensions is None:
        # Default to all numeric columns
        dimensions = df.select_dtypes(include=["number"]).columns.tolist()
    else:
        missing = set(dimensions) - set(df.columns)
        if missing:
            raise KeyError(f"Columns not found: {missing}")
    fig = px.scatter_matrix(df, dimensions=dimensions, title=title)
    fig.update_layout(template="plotly_white")
    return fig
