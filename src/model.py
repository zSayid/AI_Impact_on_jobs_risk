"""model.py
----------
Minimal predictive‑model workflow for the AI‑job‑market dataset.

The goal is to give you a **baseline** that you can improve.
It demonstrates:
* Train / test split (default 80/20).
* Optional preprocessing – drop rows with missing target, impute numeric features.
* A scikit‑learn ``RandomForestRegressor`` (good default for tabular data).
* Evaluation metrics – MAE, RMSE, R².
* Persistence – the trained model can be saved to ``model.joblib`` and loaded later.
"""

from __future__ import annotations

import pathlib
from typing import Tuple, Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def train_model(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
    max_depth: int | None = None,
) -> Tuple[Pipeline, Dict[str, float]]:
    """Train a RandomForestRegressor on the provided DataFrame.

    Parameters
    ----------
    df: pd.DataFrame
        Full data (features + target).
    target: str
        Name of the column to predict (e.g., ``"jobs_2030"``).
    test_size: float, default 0.2
        Fraction of data held out for evaluation.
    random_state: int, default 42
        Seed for reproducibility.
    n_estimators, max_depth: model hyper‑parameters.

    Returns
    -------
    Tuple[Pipeline, dict]
        * ``pipeline`` – fitted scikit‑learn pipeline (ready for ``predict``).
        * ``metrics`` – dictionary with ``mae``, ``rmse``, ``r2`` on the test set.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in the DataFrame.")

    # Separate features / target and drop rows where target is missing.
    df = df.dropna(subset=[target])
    X = df.drop(columns=[target])
    y = df[target]

    # Identify column types
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Preprocess numeric – simple imputation (median). Categorical – impute most_frequent then one‑hot.
    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Build the full pipeline.
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    pipeline.fit(X_train, y_train)

    # Evaluate
    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    metrics = {"mae": mae, "rmse": rmse, "r2": r2}

    return pipeline, metrics


def save_model(pipeline: Pipeline, path: str | pathlib.Path) -> None:
    """Persist a trained pipeline to disk via ``joblib``.

    The file is overwritten if it already exists.
    """
    path_obj = pathlib.Path(path).expanduser().resolve()
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path_obj)


def load_model(path: str | pathlib.Path) -> Pipeline:
    """Load a previously saved pipeline.

    Raises ``FileNotFoundError`` if the file does not exist.
    """
    path_obj = pathlib.Path(path).expanduser().resolve()
    if not path_obj.is_file():
        raise FileNotFoundError(f"Model file not found: {path_obj}")
    return joblib.load(path_obj)
