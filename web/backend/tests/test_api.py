import os
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
os.environ.setdefault("DATA_SOURCE", "local")  # use the models on disk, no Hugging Face check

from app.main import app  # noqa: E402  (loads every model on disk)
from app.services import models  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app)
PLOT = "A sheriff rides into a small frontier town to stop a gang of outlaws who rob the railroad."
needs_genre = pytest.mark.skipif(models.genre is None, reason="genre model not on disk")
needs_similarity = pytest.mark.skipif(models.similarity is None, reason="similarity index not on disk")

def test_empty_plot_is_rejected():
    assert client.post("/api/v1/predict", json={"plot": ""}).status_code == 422

@needs_genre
def test_info():
    r = client.get("/api/v1/info")
    assert r.status_code == 200
    assert len(r.json()["genres"]) >= 2

@needs_genre
def test_predict_returns_genre_scores():
    body = client.post("/api/v1/predict", json={"plot": PLOT}).json()
    assert body["genre"] in {s["genre"] for s in body["scores"]}
    assert 1 <= len(body["genres"]) <= 3
    assert body["genres"][0]["genre"] == body["genre"]

@pytest.mark.skipif(models.origin is None, reason="origin model not on disk")
def test_origin():
    body = client.post("/api/v1/origin", json={"plot": PLOT}).json()
    assert body["origin"] == body["scores"][0]["origin"]

@needs_similarity
def test_similar():
    body = client.post("/api/v1/similar", json={"plot": PLOT, "k": 3}).json()
    assert len(body["results"]) <= 3

@needs_similarity
def test_match():
    sim = models.similarity
    own = client.post("/api/v1/match", json={"plot": sim.plot(0)}).json()["match"]
    assert own is not None and own["id"] == 0
    assert client.post("/api/v1/match", json={"plot": PLOT}).json()["match"] is None

@needs_genre
def test_random_example():
    r = client.get("/api/v1/random-example")
    assert r.status_code == 200
    assert r.json()["plot"]
