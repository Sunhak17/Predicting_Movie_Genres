import sys
from pathlib import Path

# make the project's `src` package importable without `pip install -e .`
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
