from typing import Any

from fastapi import APIRouter, HTTPException

from app.services import models
from src.data.preprocess import origin_group

router = APIRouter()

@router.get("/info")
def info() -> dict[str, Any]:
    g = models.require_genre()
    sim = models.similarity
    return {
        "model_name": g.name,
        "cv_f1_macro": g.cv_f1,
        "genres": sorted(map(str, g.class_names.tolist())),
        "vocabulary_size": len(g.vocab),
        "test_movies": len(models.examples),
        "origins": sorted(models.origin.classes) if models.origin is not None else None,
        "all_origins": sorted(map(str, sim.meta["origin"].dropna().unique())) if sim is not None else None,
        "similar_index_size": int(sim.X.shape[0]) if sim is not None else None,
    }

@router.get("/random-example")
def random_example() -> dict[str, Any]:
    if not models.examples.empty:
        row = models.examples.sample(1).iloc[0]
        plot = str(row["plot"])
    elif models.similarity is not None and len(models.similarity):
        meta = models.similarity.meta
        row = meta.sample(1).iloc[0]
        plot = str(row["plot"]) if "plot" in meta.columns else str(row["snippet"])
    else:
        raise HTTPException(503, "Test movies not loaded. Run notebooks 02_data_cleaning -> 04_nlp_features -> 05_model_training, then restart.")
    return {
        "title": str(row["title"]),
        "year": int(row["year"]),
        "origin": str(row["origin"]),
        "origin_group": origin_group(row["origin"]),  # the origin model's class for this movie
        "genre": str(row["genre"]),
        "plot": plot,
    }
