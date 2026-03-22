#!/usr/bin/env python3
"""Traffic Congestion Prediction - Step 2: Model Training & Evaluation."""

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def load_data(path: str) -> pd.DataFrame:
    """Load the preprocessed dataset from CSV and sort by timestamp if present."""
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp", na_position="last").reset_index(drop=True)
    return df


def split_features_target(
    df: pd.DataFrame,
    target_col: str = "congestion",
    use_all_sensors: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split the dataset into features (X) and target (y)."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    if "avg_speed" not in df.columns:
        raise ValueError("Feature column 'avg_speed' not found in dataset.")

    if use_all_sensors:
        feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = {target_col}
        if "congestion_encoded" in feature_cols:
            exclude_cols.add("congestion_encoded")
        feature_cols = [c for c in feature_cols if c not in exclude_cols]
    else:
        feature_cols = ["avg_speed"]

    X = df[feature_cols]
    y = df[target_col]

    return X, y


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into training and testing sets (time-based)."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=False,
    )


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, object]:
    """Train Logistic Regression, Decision Tree, and Random Forest models."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, solver="lbfgs"),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, object]:
    """Evaluate a model and return metrics and confusion matrix."""
    y_pred = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "Confusion Matrix": confusion_matrix(y_test, y_pred),
    }

    return metrics


def compare_models(models: Dict[str, object], X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Compare model performance and return a summary table."""
    rows = []
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        rows.append(
            {
                "Model": name,
                "Accuracy": metrics["Accuracy"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"],
            }
        )

    results_df = pd.DataFrame(rows)
    return results_df


def save_models(models: Dict[str, object], output_dir: str) -> None:
    """Save trained models to disk using joblib."""
    os.makedirs(output_dir, exist_ok=True)
    for name, model in models.items():
        safe_name = name.lower().replace(" ", "_")
        path = os.path.join(output_dir, f"{safe_name}.joblib")
        dump(model, path)


def main() -> None:
    """Run the full training and evaluation pipeline."""
    input_path = "data/final_dataset.csv"
    models_dir = "models"
    df = load_data(input_path)
    use_all_sensors = False
    X, y = split_features_target(df, target_col="congestion", use_all_sensors=use_all_sensors)
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2)
    models = train_models(X_train, y_train)
    results_df = compare_models(models, X_test, y_test)
    print("\nModel Performance Summary:\n")
    print(results_df.to_string(index=False))
    print("\nConfusion Matrices:\n")
    for name, model in models.items():
        cm = confusion_matrix(y_test, model.predict(X_test))
        print(f"{name}:\n{cm}\n")

    save_models(models, models_dir)


if __name__ == "__main__":
    main()
