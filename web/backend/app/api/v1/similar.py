from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.schemas import PredictRequest, SimilarRequest
from app.services import models
from app.services.posters import fetch_poster
from src.data.preprocess import preprocess

router = APIRouter()

@router.post("/similar")
def similar(req: SimilarRequest) -> dict[str, Any]:
    sim = models.require_similarity()
    if req.movie_id is not None:
        if not sim.has(req.movie_id):
            raise HTTPException(404, "Movie not found")
        q_vec, query, exclude = sim.row(req.movie_id), sim.summary(req.movie_id), req.movie_id
        q_probs = sim.row_probs(req.movie_id)
    elif req.plot and req.plot.strip():
        clean = preprocess(req.plot)
        q_vec, query, exclude = sim.vectorize(clean), None, None
        if q_vec.nnz == 0:
            raise HTTPException(422, "None of these words are in the index vocabulary.")
        q_probs = sim.query_probs(clean)
    else:
        raise HTTPException(422, "Give a plot or a movie_id.")
    return {"query": query, "results": sim.search(q_vec, req.k, req.genre, req.origin, exclude, q_probs)}

@router.post("/match")
def match(req: PredictRequest) -> dict[str, Any]:
    """The dataset movie the plot belongs to, or null when it is not one of them."""
    sim = models.require_similarity()
    q_vec = sim.vectorize(preprocess(req.plot))
    return {"match": sim.find_match(q_vec) if q_vec.nnz else None}

# must be declared before /movies/{movie_id}
@router.get("/movies/search")
def search_movies(
    q: str = Query(min_length=1, max_length=100),
    limit: int = Query(8, ge=1, le=20),
) -> list[dict[str, Any]]:
    sim = models.require_similarity()
    q = q.strip().lower()
    if len(q) < 2:
        return []
    return [sim.summary(i) for i in sim.search_titles(q, limit)]

@router.get("/movies/{movie_id}")
def get_movie(movie_id: int) -> dict[str, Any]:
    sim = models.require_similarity()
    if not sim.has(movie_id):
        raise HTTPException(404, "Movie not found")
    return {**sim.summary(movie_id), "plot": sim.plot(movie_id)}

@router.get("/movies/{movie_id}/poster")
def get_poster(movie_id: int) -> dict[str, str | None]:
    sim = models.require_similarity()
    if not sim.has(movie_id):
        raise HTTPException(404, "Movie not found")
    wiki_url = sim.wiki_urls[movie_id]
    return {"image": fetch_poster(wiki_url) if wiki_url else None, "wiki_url": wiki_url}
