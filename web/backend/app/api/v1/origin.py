from typing import Any

from fastapi import APIRouter, HTTPException

from app.schemas import PredictRequest
from app.services import models
from src.data.preprocess import preprocess

router = APIRouter()

@router.post("/origin")
def predict_origin(req: PredictRequest) -> dict[str, Any]:
    o = models.require_origin()
    clean = preprocess(req.plot)
    if not clean:
        raise HTTPException(422, "No usable words in this plot. Try a longer English plot.")
    return o.predict(clean)
