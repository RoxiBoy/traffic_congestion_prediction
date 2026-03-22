"""Tests for preprocessing pipeline functions."""

import numpy as np
import pandas as pd

from preprocess import load_data, clean_data, create_features, create_labels


def test_load_data_csv_fallback(tmp_path):
    """load_data should fall back to CSV when raw.h5 is unavailable."""
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    df.to_csv(csv_path, index=False)

    loaded = load_data(str(csv_path), str(tmp_path / "missing.h5"))
    assert loaded.shape == (2, 2)
    assert list(loaded.columns) == ["a", "b"]


def test_clean_data_removes_missing():
    """clean_data should replace zeros with NaN and drop missing rows."""
    df = pd.DataFrame({"s1": [10, 0, 5], "s2": [7, 3, 0]})
    cleaned = clean_data(df)

    assert cleaned.isna().sum().sum() == 0
    assert len(cleaned) == 1


def test_create_features_adds_avg_speed():
    """create_features should add avg_speed column with row means."""
    df = pd.DataFrame({"s1": [10, 20], "s2": [30, 40]})
    out = create_features(df)

    assert "avg_speed" in out.columns
    assert np.allclose(out["avg_speed"].values, [20.0, 30.0])


def test_create_labels_shift_and_encode():
    """create_labels should shift avg_speed and encode congestion labels."""
    df = pd.DataFrame({"avg_speed": [70.0, 50.0, 30.0]})
    out = create_labels(df)

    assert len(out) == 2
    assert list(out["congestion_label"]) == ["Medium", "High"]
    assert list(out["congestion"]) == [1, 2]
