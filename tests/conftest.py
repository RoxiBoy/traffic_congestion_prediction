"""Shared pytest fixtures and path setup."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

# Ensure project root is on sys.path for module imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Small dataset with avg_speed and congestion labels."""
    rng = np.random.default_rng(101)
    avg_speed = rng.uniform(20, 80, size=60)
    congestion = np.where(avg_speed > 60, 0, np.where(avg_speed >= 40, 1, 2))
    return pd.DataFrame({"avg_speed": avg_speed, "congestion": congestion})


@pytest.fixture
def trained_model(sample_df):
    """RandomForest model trained on the sample dataset."""
    model = RandomForestClassifier(n_estimators=50, random_state=7)
    model.fit(sample_df[["avg_speed"]], sample_df["congestion"])
    return model
