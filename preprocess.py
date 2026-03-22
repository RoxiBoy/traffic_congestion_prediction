#!/usr/bin/env python3
"""Traffic Congestion Prediction - Step 1: Data Preprocessing & Label Creation."""

import numpy as np
import pandas as pd


def load_raw_h5(path: str) -> pd.DataFrame:
    """Load dataset from raw HDF5 and add a timestamp column."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("h5py is required to read raw.h5") from exc

    with h5py.File(path, "r") as f:
        cols = [c.decode("utf-8") for c in f["df/axis0"][:]]
        index = pd.to_datetime(f["df/axis1"][:], unit="ns")
        values = f["df/block0_values"][:]

    df = pd.DataFrame(values, columns=cols)
    df.insert(0, "timestamp", index)
    return df


def load_data(csv_path: str, raw_h5_path: str) -> pd.DataFrame:
    """Load dataset from raw.h5 if present; otherwise fall back to CSV."""
    try:
        return load_raw_h5(raw_h5_path)
    except Exception:
        return pd.read_csv(csv_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Replace 0 values with NaN and drop rows with missing values."""
    df = df.replace(0, np.nan)
    df = df.dropna()
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create avg_speed as the mean of all sensor columns per row."""
    sensor_cols = df.select_dtypes(include=[np.number]).columns
    if len(sensor_cols) == 0:
        raise ValueError("No numeric sensor columns found to compute avg_speed.")
    df = df.copy()
    df["avg_speed"] = df[sensor_cols].mean(axis=1)
    return df


def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Create congestion labels from future avg_speed and encode them numerically."""
    df = df.copy()
    df["future_avg_speed"] = df["avg_speed"].shift(-1)

    conditions = [
        df["future_avg_speed"] > 60,
        (df["future_avg_speed"] >= 40) & (df["future_avg_speed"] <= 60),
        df["future_avg_speed"] < 40,
    ]
    choices = ["Low", "Medium", "High"]
    df["congestion_label"] = np.select(conditions, choices, default="Medium")

    label_map = {"Low": 0, "Medium": 1, "High": 2}
    df["congestion"] = df["congestion_label"].map(label_map)
    df = df.dropna(subset=["future_avg_speed", "congestion"])
    df = df.drop(columns=["future_avg_speed"])

    return df


def save_data(df: pd.DataFrame, path: str) -> None:
    """Save the processed dataset to a CSV file."""
    df.to_csv(path, index=False)


def main() -> None:
    """Run the full preprocessing pipeline."""
    input_csv_path = "data/traffic.csv"
    input_h5_path = "data/raw.h5"
    output_path = "data/final_dataset.csv"
    df = load_data(input_csv_path, input_h5_path)
    df = clean_data(df)
    df = create_features(df)
    df = create_labels(df)
    save_data(df, output_path)
    print(df.head(5))


if __name__ == "__main__":
    main()
