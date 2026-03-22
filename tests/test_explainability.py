"""Tests for SHAP explainability functions."""

import numpy as np
import pandas as pd
import shap

from explain_traffic import generate_shap_summary, generate_shap_waterfall


def test_shap_explainer_output_shape(sample_df, trained_model):
    """SHAP explainer should produce values with expected shape."""
    X = sample_df[["avg_speed"]]
    explainer = shap.Explainer(trained_model, X)
    shap_values = explainer(X[:5])
    assert shap_values.values.shape[0] == 5


def test_shap_plots_saved(sample_df, trained_model, tmp_path):
    """SHAP summary and waterfall plots should save to disk."""
    X = sample_df[["avg_speed"]]
    out_summary = generate_shap_summary(trained_model, X, X, str(tmp_path), suffix="rf")
    out_waterfall, _ = generate_shap_waterfall(trained_model, X, X, str(tmp_path), suffix="rf")

    assert (tmp_path / "shap_summary_rf.png").exists()
    assert (tmp_path / "shap_waterfall_rf.png").exists()
