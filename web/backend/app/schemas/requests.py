from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    plot: str = Field(min_length=1, max_length=30_000)

class SimilarRequest(BaseModel):
    plot: str | None = Field(default=None, max_length=30_000)
    movie_id: int | None = None  # search "movies like this one" instead of a plot
    k: int = Field(default=5, ge=1, le=50)
    genre: str | None = None  # only return movies of this genre
    origin: str | None = None  # only return movies of this origin
