"""Tests for model training functions."""

import numpy as np
import pandas as pd
from joblib import load as joblib_load
from sklearn.ensemble import RandomForestClassifier

from train_models import split_features_target, split_train_test, train_models, save_models


def _make_training_df(n: int = 60) -> pd.DataFrame:
    """Create a small synthetic dataset for training tests."""
    rng = np.random.default_rng(42)
    avg_speed = rng.uniform(20, 80, size=n)
    congestion = np.where(avg_speed > 60, 0, np.where(avg_speed >= 40, 1, 2))
    return pd.DataFrame({"avg_speed": avg_speed, "congestion": congestion})


def test_train_models_runs():
    """train_models should return fitted model objects without errors."""
    df = _make_training_df()
    X, y = split_features_target(df, use_all_sensors=False)
    X_train, _, y_train, _ = split_train_test(X, y, test_size=0.2)

    models = train_models(X_train, y_train)
    assert "Random Forest" in models
    assert "Decision Tree" in models
    assert "Logistic Regression" in models


def test_save_models_and_load(tmp_path):
    """save_models should persist models and allow loading back."""
    df = _make_training_df()
    X, y = split_features_target(df, use_all_sensors=False)
    X_train, _, y_train, _ = split_train_test(X, y, test_size=0.2)

    models = train_models(X_train, y_train)
    save_models(models, str(tmp_path))

    rf_path = tmp_path / "random_forest.joblib"
    assert rf_path.exists()

    rf_model = joblib_load(rf_path)
    assert isinstance(rf_model, RandomForestClassifier)
