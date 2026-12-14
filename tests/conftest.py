import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_SOURCE", "local")  # tests never contact Drive / Hugging Face

@pytest.fixture
def sample_df() -> pd.DataFrame:
    # 30 synthetic plots: 3 genres x 10, with citation markers to clean
    return pd.read_csv(ROOT / "tests" / "fixtures" / "sample_plots.csv")
