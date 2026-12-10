"""Shared paths and fixtures for the tests.

The dataset and trained runs are not in the repository (see README), so tests that need them
are skipped when they are missing instead of failing.
"""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "processed_dataset.csv"
MODELS_DIR = ROOT / "models"

# the runs the web app can load (same list as RUNS in app/app.py)
APP_RUNS = ["cnn_bigru_attn_mlp_tfidf", "deepfm_cnn_bigru"]


@pytest.fixture(scope="session")
def processed_dataset() -> pd.DataFrame:
    if not DATASET.exists():
        pytest.skip("dataset/processed_dataset.csv not found (run preprocessing.ipynb)")
    # same reading options as training.prepare_data, so strings like "null" stay strings
    return pd.read_csv(DATASET, keep_default_na=False, na_values=[])
