from fastapi import HTTPException

from src.inference.predict import load_predictors
from src.models.genre import GenreClassifier
from src.models.origin import OriginClassifier
from src.models.similarity import SimilarityIndex

# loaded once at startup; a missing model stays None and its card says "not loaded"
_p = load_predictors()
genre = _p.genre
origin = _p.origin
similarity = _p.similarity
examples = _p.examples

def require_genre() -> GenreClassifier:
    if genre is None:
        raise HTTPException(
            503, "Genre model not loaded. Run notebooks 02_data_cleaning -> 04_nlp_features -> 05_model_training, then restart."
        )
    return genre

def require_origin() -> OriginClassifier:
    if origin is None:
        raise HTTPException(503, "Origin model not loaded. Run notebook 05_model_training (Part B), then restart.")
    return origin

def require_similarity() -> SimilarityIndex:
    if similarity is None:
        raise HTTPException(503, "Similar-movie index not loaded. Run notebook 05_model_training (Part C), then restart.")
    return similarity
