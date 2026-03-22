#!/usr/bin/env python3
"""Traffic Congestion Prediction - Step 3: Model Explanation & Visualization."""

import argparse
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from joblib import load
from sklearn.metrics import confusion_matrix


LABEL_MAP: Dict[int, str] = {0: "Low", 1: "Medium", 2: "High"}


def load_model(model_dir: str, model_name: str):
    """Load a trained model from disk."""
    name_map = {
        "random_forest": "random_forest.joblib",
        "decision_tree": "decision_tree.joblib",
        "logistic_regression": "logistic_regression.joblib",
    }
    model_file = name_map.get(model_name, model_name)
    if not model_file.endswith(".joblib"):
        model_file = f"{model_file}.joblib"

    model_path = os.path.join(model_dir, model_file)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    return load(model_path), model_path


def load_data(path: str) -> pd.DataFrame:
    """Load dataset and ensure chronological order if timestamp exists."""
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp", na_position="last").reset_index(drop=True)
    return df


def select_features(
    df: pd.DataFrame,
    target_col: str = "congestion",
    use_all_sensors: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Select feature matrix X and target y."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    if use_all_sensors:
        feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = {target_col}
        if "congestion_encoded" in feature_cols:
            exclude_cols.add("congestion_encoded")
        feature_cols = [c for c in feature_cols if c not in exclude_cols]
    else:
        if "avg_speed" not in df.columns:
            raise ValueError("Feature column 'avg_speed' not found in dataset.")
        feature_cols = ["avg_speed"]

    X = df[feature_cols]
    y = df[target_col]
    return X, y


def time_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Time-based split (no shuffle)."""
    split_idx = int(len(X) * (1 - test_size))
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    return X_train, X_test, y_train, y_test


def ensure_output_dir(path: str) -> None:
    """Create output directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def plot_avg_speed_distribution(df: pd.DataFrame, out_dir: str) -> str:
    """Plot distribution of avg_speed."""
    plt.figure(figsize=(8, 5))
    plt.hist(df["avg_speed"], bins=30, color="#3b82f6", edgecolor="black")
    plt.title("Distribution of Average Speed")
    plt.xlabel("Average Speed")
    plt.ylabel("Frequency")
    out_path = os.path.join(out_dir, "avg_speed_distribution.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_congestion_counts(df: pd.DataFrame, out_dir: str) -> str:
    """Plot count of congestion classes."""
    if "congestion_label" in df.columns:
        counts = df["congestion_label"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        labels = counts.index.tolist()
    else:
        counts = df["congestion"].map(LABEL_MAP).value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        labels = counts.index.tolist()

    plt.figure(figsize=(6, 4))
    plt.bar(labels, counts.values, color=["#22c55e", "#f59e0b", "#ef4444"], edgecolor="black")
    plt.title("Congestion Class Counts")
    plt.xlabel("Congestion Level")
    plt.ylabel("Count")
    out_path = os.path.join(out_dir, "congestion_counts.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, out_dir: str, suffix: str) -> str:
    """Plot confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1, 2], ["Low", "Medium", "High"])
    plt.yticks([0, 1, 2], ["Low", "Medium", "High"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    out_path = os.path.join(out_dir, f"confusion_matrix_{suffix}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def generate_shap_summary(model, X_train: pd.DataFrame, X_test: pd.DataFrame, out_dir: str, suffix: str) -> str:
    """Generate and save SHAP summary plot."""
    background = X_train.sample(min(200, len(X_train)), random_state=42)
    explainer = shap.Explainer(model, background)

    sample_size = min(1000, len(X_test))
    X_sample = X_test.sample(sample_size, random_state=42)
    shap_values = explainer(X_sample)

    n_features = X_sample.shape[1]
    values = shap_values.values

    plt.figure()
    if n_features == 1:
        if values.ndim == 3:
            mean_abs = np.mean(np.abs(values), axis=(0, 2))
        else:
            mean_abs = np.mean(np.abs(values), axis=0)
        plt.bar(X_sample.columns, mean_abs, color="#6366f1", edgecolor="black")
        plt.title("SHAP Feature Importance (Single Feature)")
        plt.ylabel("Mean |SHAP value|")
    else:
        if values.ndim == 3:
            class_arrays = [values[:, :, i] for i in range(values.shape[2])]
            shap.summary_plot(class_arrays, X_sample, show=False)
        else:
            shap.summary_plot(shap_values, X_sample, show=False)

    out_path = os.path.join(out_dir, f"shap_summary_{suffix}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def generate_shap_waterfall(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    out_dir: str,
    suffix: str,
    sample_index: int = -1,
) -> Tuple[str, int]:
    """Generate and save SHAP waterfall plot for a single sample."""
    background = X_train.sample(min(200, len(X_train)), random_state=42)
    explainer = shap.Explainer(model, background)

    X_single = X_test.iloc[[sample_index]]
    shap_values = explainer(X_single, check_additivity=False)

    pred_class = int(model.predict(X_single)[0])
    ex = shap_values[0]

    if np.ndim(ex.values) == 2:
        values = ex.values[:, pred_class]
        base_values = ex.base_values[pred_class]
        ex_plot = shap.Explanation(
            values=values,
            base_values=base_values,
            data=ex.data,
            feature_names=ex.feature_names,
        )
    else:
        ex_plot = ex

    plt.figure()
    shap.plots.waterfall(ex_plot, show=False)
    out_path = os.path.join(out_dir, f"shap_waterfall_{suffix}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

    return out_path, pred_class


def print_latest_predictions(df: pd.DataFrame, model, use_all_sensors: bool, n: int = 5) -> None:
    """Print predictions for the latest timestamps."""
    if "timestamp" not in df.columns:
        return

    latest = df.sort_values("timestamp").tail(n)
    X_latest, _ = select_features(latest, use_all_sensors=use_all_sensors)
    preds = model.predict(X_latest)

    out_df = latest[["timestamp", "avg_speed"]].copy()
    out_df["predicted_congestion"] = [LABEL_MAP[int(p)] for p in preds]

    print("\nLatest Predictions (Most Recent Timestamps):")
    print(out_df.to_string(index=False))


def run_for_model(
    model_name: str,
    model_dir: str,
    df: pd.DataFrame,
    use_all_sensors: bool,
    output_dir: str,
) -> None:
    """Run explanations and visualizations for a single model."""
    model, model_path = load_model(model_dir, model_name)

    X, y = select_features(df, use_all_sensors=use_all_sensors)

    X_train, X_test, y_train, y_test = time_split(X, y, test_size=0.2)

    y_pred = model.predict(X_test)
    plot_confusion_matrix(y_test, y_pred, output_dir, suffix=model_name)

    generate_shap_summary(model, X_train, X_test, output_dir, suffix=model_name)
    waterfall_path, pred_class = generate_shap_waterfall(
        model, X_train, X_test, output_dir, suffix=model_name
    )

    pred_label = LABEL_MAP[pred_class]
    print(f"\nModel: {model_name}")
    print(f"Sample Prediction (latest test row): {pred_label}")
    print(f"SHAP waterfall saved to: {waterfall_path}")
    print(f"Model loaded from: {model_path}")

    print_latest_predictions(df, model, use_all_sensors=use_all_sensors, n=5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain traffic congestion model predictions with SHAP.")
    parser.add_argument(
        "--model",
        default="random_forest",
        help="Model name (random_forest, decision_tree, logistic_regression, all)",
    )
    parser.add_argument("--all-sensors", action="store_true", help="Use all numeric sensor columns as features")
    args = parser.parse_args()

    data_path = "data/final_dataset.csv"
    model_dir = "models"
    output_dir = "outputs"

    ensure_output_dir(output_dir)
    df = load_data(data_path)

    plot_avg_speed_distribution(df, output_dir)
    plot_congestion_counts(df, output_dir)

    if args.model == "all":
        model_names = ["random_forest", "decision_tree", "logistic_regression"]
    else:
        model_names = [args.model]

    for model_name in model_names:
        run_for_model(model_name, model_dir, df, args.all_sensors, output_dir)

    print("\nAll plots saved to outputs/")


if __name__ == "__main__":
    main()
