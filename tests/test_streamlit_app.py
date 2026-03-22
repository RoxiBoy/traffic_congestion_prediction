"""Optional tests for the Streamlit app."""

import os
import pytest


def test_streamlit_app_smoke():
    """App should load without crashing and render key elements."""
    try:
        from streamlit.testing.v1 import AppTest
    except Exception:
        pytest.skip("streamlit.testing.v1 not available")

    os.environ["APP_TEST_MODE"] = "1"

    app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "final_dataset.csv"))
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "random_forest.joblib"))

    if not os.path.exists(data_path) or not os.path.exists(model_path):
        pytest.skip("Required data/model files not found")

    at = AppTest.from_file(app_path)
    at.run(timeout=20)

    assert not at.exception
    assert at.title[0].value == "Traffic Congestion Prediction Dashboard"
