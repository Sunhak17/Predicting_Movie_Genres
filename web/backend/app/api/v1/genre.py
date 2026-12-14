from typing import Any

from fastapi import APIRouter, HTTPException

from app.schemas import PredictRequest
from app.services import models
from src.data.preprocess import preprocess

router = APIRouter()

@router.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    g = models.require_genre()
    clean = preprocess(req.plot)
    n_known = g.known_words(clean)
    if n_known == 0:
        raise HTTPException(422, "None of these words are in the model's vocabulary. Try a longer English plot.")
    return {
        **g.predict(clean),
        "known_words": n_known,
        "origin": models.origin.predict(clean) if models.origin is not None else None,
    }
