from dataclasses import dataclass, field

import pandas as pd

from src.data.loader import DATA_RAW_DIR, load_dataset, load_model
from src.models.genre import GenreClassifier
from src.models.origin import OriginClassifier
from src.models.similarity import SimilarityIndex

EXAMPLE_COLS = ["title", "year", "origin", "genre", "plot"]

@dataclass
class Predictors:
    genre: GenreClassifier | None = None
    origin: OriginClassifier | None = None
    similarity: SimilarityIndex | None = None
    examples: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=EXAMPLE_COLS))

def load_predictors() -> Predictors:
    p = Predictors()

    multi = load_model("genre_multilabel")
    if multi is not None:
        p.genre = GenreClassifier.from_multilabel(multi)
    else:
        pipeline, encoder = load_model("genre_model"), load_model("genre_label_encoder")
        if pipeline is not None and encoder is not None:
            p.genre = GenreClassifier(pipeline, encoder, load_model("genre_all_models") or {})

    origin = load_model("origin_model")
    p.origin = OriginClassifier(origin) if origin is not None else None

    movies_pre = load_dataset("movies_preprocessed")
    sim = load_model("similarity_index")
    if sim is not None:
        p.similarity = SimilarityIndex(sim, movies_pre, DATA_RAW_DIR / "wiki_movie_plots_deduped.csv")
        if p.genre is not None and p.genre.multi_label and p.origin is not None:
            p.similarity.set_label_models(p.genre.pipeline, p.origin.pipeline)

    test = load_dataset("test")
    if test is not None and movies_pre is not None:
        full = movies_pre.loc[:, ["plot_clean", "plot"]].drop_duplicates(subset=["plot_clean"])
        p.examples = test.merge(full, on="plot_clean", how="inner").loc[:, EXAMPLE_COLS]
    return p
