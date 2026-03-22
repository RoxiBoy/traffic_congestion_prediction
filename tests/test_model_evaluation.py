"""Tests for evaluation functions and end-to-end behavior."""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from preprocess import clean_data, create_features, create_labels
from train_models import evaluate_model, compare_models, split_features_target, split_train_test, train_models
from explain_traffic import generate_shap_waterfall


def _make_eval_df(n: int = 90) -> pd.DataFrame:
    """Create a small dataset with all classes present."""
    rng = np.random.default_rng(123)
    avg_speed = rng.uniform(20, 80, size=n)
    congestion = np.where(avg_speed > 60, 0, np.where(avg_speed >= 40, 1, 2))
    return pd.DataFrame({"avg_speed": avg_speed, "congestion": congestion})


def test_evaluate_model_metrics():
    """evaluate_model should return expected keys and valid metric ranges."""
    df = _make_eval_df()
    X = df[["avg_speed"]]
    y = df["congestion"]

    model = DecisionTreeClassifier(random_state=0)
    model.fit(X, y)

    metrics = evaluate_model(model, X, y)
    assert set(metrics.keys()) == {"Accuracy", "Precision", "Recall", "Confusion Matrix"}
    assert 0.0 <= metrics["Accuracy"] <= 1.0
    assert 0.0 <= metrics["Precision"] <= 1.0
    assert 0.0 <= metrics["Recall"] <= 1.0
    assert metrics["Confusion Matrix"].shape == (3, 3)


def test_compare_models_table():
    """compare_models should return a dataframe with expected columns."""
    df = _make_eval_df()
    X, y = split_features_target(df, use_all_sensors=False)
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2)

    models = train_models(X_train, y_train)
    table = compare_models(models, X_test, y_test)

    assert set(table.columns) == {"Model", "Accuracy", "Precision", "Recall"}
    assert len(table) == 3


def test_end_to_end_pipeline(tmp_path):
    """End-to-end test: preprocess -> train -> predict -> SHAP waterfall."""
    sensors = pd.DataFrame({
        "s1": np.linspace(20, 80, 40),
        "s2": np.linspace(30, 70, 40),
    })

    df = clean_data(sensors)
    df = create_features(df)
    df = create_labels(df)

    X, y = split_features_target(df, use_all_sensors=False)
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2)

    models = train_models(X_train, y_train)
    rf = models["Random Forest"]

    preds = rf.predict(X_test)
    assert set(np.unique(preds)).issubset({0, 1, 2})

    out_path, pred_class = generate_shap_waterfall(rf, X_train, X_test, str(tmp_path), suffix="rf")
    assert pred_class in {0, 1, 2}
    assert (tmp_path / "shap_waterfall_rf.png").exists()
