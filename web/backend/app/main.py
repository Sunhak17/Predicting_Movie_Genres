from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import genre, info, origin, similar
from app.core.config import API_PREFIX, CORS_ORIGINS

app = FastAPI(title="Movie Plot Analyzer")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

for module in (info, genre, origin, similar):
    app.include_router(module.router, prefix=API_PREFIX)
