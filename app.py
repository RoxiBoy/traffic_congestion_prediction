#!/usr/bin/env python3
"""Traffic Congestion Prediction - Streamlit Dashboard."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import streamlit as st
from joblib import load
from sklearn.metrics import confusion_matrix


LABEL_MAP: Dict[int, str] = {0: "Low", 1: "Medium", 2: "High"}
LABEL_STYLE: Dict[str, Tuple[str, str]] = {
    "Low": ("#d1fae5", "#064e3b"),
    "Medium": ("#fef3c7", "#7c2d12"),
    "High": ("#fee2e2", "#7f1d1d"),
}

DATA_PATH = "data/final_dataset.csv"
MODEL_PATH = "models/random_forest.joblib"
OUTPUT_DIR = "outputs"


@st.cache_resource
def load_model(path: str):
    """Load a trained model from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return load(path)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Load dataset and ensure chronological order if timestamp exists."""
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp", na_position="last").reset_index(drop=True)
    return df


def get_numeric_feature_cols(df: pd.DataFrame, target_col: str = "congestion") -> List[str]:
    """Return numeric feature columns excluding target columns."""
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = {target_col, "congestion_encoded"}
    return [c for c in cols if c not in exclude]


def select_features(
    df: pd.DataFrame,
    use_all_sensors: bool,
    model=None,
) -> Tuple[pd.DataFrame, List[str], str | None]:
    """Select features, optionally adjusting for model feature count."""
    message = None

    if use_all_sensors:
        feature_cols = get_numeric_feature_cols(df)
    else:
        if "avg_speed" not in df.columns:
            raise ValueError("Feature column 'avg_speed' not found.")
        feature_cols = ["avg_speed"]

    X = df[feature_cols]

    if model is not None and hasattr(model, "n_features_in_"):
        expected = int(model.n_features_in_)
        if X.shape[1] != expected:
            if expected == 1 and "avg_speed" in df.columns:
                feature_cols = ["avg_speed"]
                X = df[feature_cols]
                message = "Model expects 1 feature; using avg_speed only."
            else:
                all_cols = get_numeric_feature_cols(df)
                if len(all_cols) == expected:
                    feature_cols = all_cols
                    X = df[feature_cols]
                    message = "Model expects all sensors; using all numeric sensor columns."
                else:
                    raise ValueError(
                        f"Feature count mismatch: model expects {expected}, but got {X.shape[1]}"
                    )

    return X, feature_cols, message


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


def save_current_fig(path: str) -> None:
    """Save the current matplotlib figure."""
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")


def plot_avg_speed_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot distribution of avg_speed."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["avg_speed"], bins=30, color="#3b82f6", edgecolor="black")
    ax.set_title("Distribution of Average Speed")
    ax.set_xlabel("Average Speed")
    ax.set_ylabel("Frequency")
    return fig


def plot_congestion_counts(df: pd.DataFrame) -> plt.Figure:
    """Plot count of congestion classes."""
    if "congestion_label" in df.columns:
        counts = df["congestion_label"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        labels = counts.index.tolist()
    else:
        counts = df["congestion"].map(LABEL_MAP).value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        labels = counts.index.tolist()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, counts.values, color=["#22c55e", "#f59e0b", "#ef4444"], edgecolor="black")
    ax.set_title("Congestion Class Counts")
    ax.set_xlabel("Congestion Level")
    ax.set_ylabel("Count")
    return fig


def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray) -> plt.Figure:
    """Plot confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig


def generate_shap_summary_plot(model, X_train: pd.DataFrame, X_test: pd.DataFrame) -> plt.Figure:
    """Generate SHAP summary plot for feature importance."""
    background = X_train.sample(min(200, len(X_train)), random_state=42)
    explainer = shap.Explainer(model, background)

    sample_size = min(1000, len(X_test))
    X_sample = X_test.sample(sample_size, random_state=42)
    shap_values = explainer(X_sample, check_additivity=False)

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

    return plt.gcf()


def generate_shap_waterfall_plot(model, X_train: pd.DataFrame, X_single: pd.DataFrame) -> Tuple[plt.Figure, int]:
    """Generate SHAP waterfall plot for a single sample."""
    background = X_train.sample(min(200, len(X_train)), random_state=42)
    explainer = shap.Explainer(model, background)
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
    return plt.gcf(), pred_class


def main() -> None:
    st.set_page_config(page_title="Traffic Congestion Dashboard", layout="wide")
    st.title("Traffic Congestion Prediction Dashboard")
    test_mode = os.getenv("APP_TEST_MODE") == "1"

    st.sidebar.header("Controls")
    use_all_sensors = st.sidebar.toggle("Use All Sensor Features", value=False)
    latest_count = st.sidebar.slider("Latest rows to display", 5, 50, 10)

    auto_refresh = st.sidebar.toggle("Auto-refresh", value=False)
    refresh_minutes = st.sidebar.slider("Refresh interval (minutes)", 5, 10, 5)

    if auto_refresh:
        try:
            from streamlit import st_autorefresh

            st_autorefresh(interval=refresh_minutes * 60 * 1000, key="traffic_refresh")
        except Exception:
            st.sidebar.info("Auto-refresh requires a newer Streamlit version.")

    model = load_model(MODEL_PATH)
    df = load_data(DATA_PATH)

    ensure_output_dir(OUTPUT_DIR)

    if "timestamp" in df.columns:
        min_ts = df["timestamp"].min()
        max_ts = df["timestamp"].max()
        date_value = st.sidebar.date_input(
            "Filter by date", value=(min_ts.date(), max_ts.date())
        )
        if isinstance(date_value, tuple):
            start_date, end_date = date_value
        else:
            start_date = end_date = date_value
        df = df[(df["timestamp"].dt.date >= start_date) & (df["timestamp"].dt.date <= end_date)]

    if df.empty:
        st.error("No data available after applying filters.")
        return

    X, feature_cols, msg = select_features(df, use_all_sensors=use_all_sensors, model=model)
    if msg:
        st.warning(msg)
    effective_all_sensors = len(feature_cols) > 1

    y = df["congestion"] if "congestion" in df.columns else None

    st.subheader("Latest Predictions")
    latest_df = df.tail(latest_count).copy()
    X_latest = X.tail(latest_count)
    latest_preds = model.predict(X_latest)
    latest_df["predicted_congestion"] = [LABEL_MAP[int(p)] for p in latest_preds]

    def highlight_congestion(row):
        bg, fg = LABEL_STYLE.get(row["predicted_congestion"], ("#ffffff", "#111827"))
        return [f"background-color: {bg}; color: {fg}; font-weight: 600"] * len(row)

    display_cols = [c for c in ["timestamp", "avg_speed", "predicted_congestion"] if c in latest_df.columns]
    styled = latest_df[display_cols].style.apply(highlight_congestion, axis=1)
    st.dataframe(styled, use_container_width=True)

    csv_bytes = latest_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button("Download Latest Predictions CSV", csv_bytes, "latest_predictions.csv")

    st.subheader("Visualizations")
    col1, col2 = st.columns(2)

    with col1:
        fig = plot_avg_speed_distribution(df)
        st.pyplot(fig)
        save_current_fig(os.path.join(OUTPUT_DIR, "avg_speed_distribution.png"))

    with col2:
        fig = plot_congestion_counts(df)
        st.pyplot(fig)
        save_current_fig(os.path.join(OUTPUT_DIR, "congestion_counts.png"))

    if y is not None:
        X_train, X_test, y_train, y_test = time_split(X, y, test_size=0.2)
        y_pred = model.predict(X_test)
        fig = plot_confusion_matrix(y_test, y_pred)
        st.pyplot(fig)
        save_current_fig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))

    st.subheader("SHAP Feature Importance")
    X_train, X_test, _, _ = time_split(X, df["congestion"], test_size=0.2)
    if test_mode:
        st.info("SHAP plots disabled in test mode.")
    else:
        fig = generate_shap_summary_plot(model, X_train, X_test)
        st.pyplot(fig)
        save_current_fig(os.path.join(OUTPUT_DIR, "shap_summary.png"))

    st.subheader("SHAP Waterfall for Selected Timestamp")
    if "timestamp" in df.columns:
        ts_options = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        selected_ts = st.selectbox("Select Timestamp", ts_options, index=len(ts_options) - 1)
        idx = ts_options.index(selected_ts)
        X_single = X.iloc[[idx]]
    else:
        X_single = X.tail(1)

    if test_mode:
        pred_class = int(model.predict(X_single)[0])
    else:
        fig, pred_class = generate_shap_waterfall_plot(model, X_train, X_single)
        st.pyplot(fig)
        save_current_fig(os.path.join(OUTPUT_DIR, "shap_waterfall.png"))
    st.caption(f"Predicted congestion: {LABEL_MAP[pred_class]}")

    st.subheader("Interactive Prediction")
    if effective_all_sensors:
        st.info("Using all sensors. Select a timestamp as a template for sensor values.")
        if "timestamp" in df.columns:
            template_ts = st.selectbox("Template Timestamp", ts_options, index=len(ts_options) - 1, key="template_ts")
            template_idx = ts_options.index(template_ts)
            X_input = X.iloc[[template_idx]]
        else:
            X_input = X.tail(1)
    else:
        avg_speed = st.number_input("Average Speed", min_value=0.0, max_value=120.0, value=float(X["avg_speed"].median()))
        X_input = pd.DataFrame({"avg_speed": [avg_speed]})

    pred = model.predict(X_input)[0]
    pred_label = LABEL_MAP[int(pred)]
    st.write(f"Predicted future congestion: **{pred_label}**")

    if test_mode:
        return
    fig, _ = generate_shap_waterfall_plot(model, X_train, X_input)
    st.pyplot(fig)
    save_current_fig(os.path.join(OUTPUT_DIR, "shap_waterfall_input.png"))


if __name__ == "__main__":
    main()
