import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]  # web/backend
API_PREFIX = "/api/v1"
# comma-separated, e.g. "http://localhost:5173"; the Vite dev server proxies /api, so "*" is only for direct calls
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()]
POSTER_CACHE_PATH = BACKEND_DIR / "poster_cache.json"
