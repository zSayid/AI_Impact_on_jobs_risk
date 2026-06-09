"""main.py
----------
Entry point for the AI‑job‑market impact project.

Usage examples (run from the repository root):

```bash
# Run only EDA and save figures under ./outputs
python src/main.py --file data.csv --eda

# Generate interactive Plotly visualisations (saved as HTML)
python src/main.py --file data.csv --visualize

# Train a baseline model (you must specify the target column)
python src/main.py --file data.csv --model --target jobs_2030
```

All flags can be combined; the script will execute them in the order
``EDA → Visualisation → Model``.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import List

import pandas as pd

# Local imports – the modules live in the same package.
from load_data import load_csv, preview
from eda import summary_statistics, missing_report, plot_histograms, plot_correlation_heatmap
from visualize import line_over_time, bar_by_category, scatter_matrix
from model import train_model, save_model


def ensure_output_dir() -> pathlib.Path:
    out_dir = pathlib.Path("outputs")
    out_dir.mkdir(exist_ok=True)
    return out_dir


def run_eda(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    # Print a quick console preview.
    head, miss = preview(df)
    print("\n--- Data preview (first 5 rows) ---")
    print(head)
    print("\n--- Missing‑value report ---")
    print(miss)

    # Summary stats for numeric columns.
    try:
        stats = summary_statistics(df)
        print("\n--- Summary statistics (numeric) ---")
        print(stats)
    except ValueError as e:
        print(f"[EDA] Warning: {e}")

    # Visualizations – save as PNG files.
    try:
        fig_hist = plot_histograms(df)
        hist_path = out_dir / "histograms.png"
        fig_hist.savefig(hist_path, dpi=150)
        print(f"[EDA] Histograms saved to {hist_path}")
    except Exception as e:
        print(f"[EDA] Failed to create histograms: {e}")
    try:
        fig_corr = plot_correlation_heatmap(df)
        corr_path = out_dir / "correlation_heatmap.png"
        fig_corr.savefig(corr_path, dpi=150)
        print(f"[EDA] Correlation heatmap saved to {corr_path}")
    except Exception as e:
        print(f"[EDA] Failed to create correlation heatmap: {e}")


def run_visualizations(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    # The dataset may contain a time column like "year" or "date". If present, we will plot a simple line chart.
    time_candidates = [c for c in df.columns if "year" in c.lower() or "date" in c.lower()]
    metric_candidates = df.select_dtypes(include=["number"]).columns.tolist()
    metric_candidates = [c for c in metric_candidates if c not in time_candidates]

    if time_candidates and metric_candidates:
        time_col = time_candidates[0]
        # Take up to three numeric metrics for illustration.
        metrics = metric_candidates[:3]
        try:
            fig_line = line_over_time(df, time_col=time_col, metric_cols=metrics, title="Trend Over Time")
            line_path = out_dir / "trend_over_time.html"
            fig_line.write_html(str(line_path))
            print(f"[Viz] Line‑over‑time chart saved to {line_path}")
        except Exception as e:
            print(f"[Viz] Failed line‑over‑time plot: {e}")
    else:
        print("[Viz] No obvious time column or numeric metrics found for line plot.")

    # Bar by category – pick a categorical column if any.
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols and metric_candidates:
        cat = cat_cols[0]
        val = metric_candidates[0]
        try:
            fig_bar = bar_by_category(df, category_col=cat, value_col=val, agg_func="sum", title=f"Sum of {val} by {cat}")
            bar_path = out_dir / "bar_by_category.html"
            fig_bar.write_html(str(bar_path))
            print(f"[Viz] Bar chart saved to {bar_path}")
        except Exception as e:
            print(f"[Viz] Failed bar‑by‑category plot: {e}")
    else:
        print("[Viz] No suitable categorical + numeric pair for bar chart.")

    # Scatter matrix for a quick pair‑wise view of numeric dimensions.
    if len(metric_candidates) >= 2:
        try:
            fig_scatter = scatter_matrix(df, dimensions=metric_candidates[:5], title="Scatter Matrix")
            scatter_path = out_dir / "scatter_matrix.html"
            fig_scatter.write_html(str(scatter_path))
            print(f"[Viz] Scatter matrix saved to {scatter_path}")
        except Exception as e:
            print(f"[Viz] Failed scatter matrix: {e}")
    else:
        print("[Viz] Not enough numeric columns for scatter matrix.")


def run_model(df: pd.DataFrame, target: str, out_dir: pathlib.Path) -> None:
    try:
        pipeline, metrics = train_model(df, target=target)
        print("\n--- Model evaluation metrics ---")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
        model_path = out_dir / "model.joblib"
        save_model(pipeline, model_path)
        print(f"[Model] Trained model saved to {model_path}")
    except Exception as e:
        print(f"[Model] Training failed: {e}")


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Job‑Market impact analysis toolbox")
    parser.add_argument("--file", required=True, help="Path to the CSV dataset file")
    parser.add_argument("--eda", action="store_true", help="Run exploratory data analysis and save figures")
    parser.add_argument("--visualize", action="store_true", help="Create interactive Plotly visualisations")
    parser.add_argument("--model", action="store_true", help="Train a baseline regression model")
    parser.add_argument("--target", help="Target column name for model training (required if --model is set)")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    out_dir = ensure_output_dir()

    # Load the data.
    try:
        df = load_csv(args.file)
        print(f"[Info] Loaded data from {args.file} (rows: {len(df)}, columns: {len(df.columns)})")
    except Exception as exc:
        print(f"[Error] Failed to load CSV: {exc}")
        return 1

    # Execute requested stages.
    if args.eda:
        run_eda(df, out_dir)
    if args.visualize:
        run_visualizations(df, out_dir)
    if args.model:
        if not args.target:
            print("[Error] --model requires --target to specify the prediction column.")
            return 1
        run_model(df, args.target, out_dir)

    print("\nAll requested steps completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
