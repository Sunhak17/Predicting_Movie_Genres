from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocess import text_or_none

# a plot this similar to a movie in the dataset is that movie itself: left out of its own similar list
MATCH_THRESHOLD = 0.9
# a short summary of a dataset movie scores far below that, so it is a "likely" match when the top movie
# is the same by cosine and by word coverage, and beats the runner-up by this factor
# (on 35-word plot excerpts: finds 91% of movies, never the wrong one, ~1% false matches on unseen plots)
LIKELY_MATCH_RATIO = 1.4

def _strings(values: Any) -> list[str | None]:
    return [v if isinstance(v, str) and v.strip() else None for v in values]

def _directors(values: Any) -> list[str | None]:
    return [d if isinstance(d, str) and d.strip() and d.lower() != "unknown" else None for d in values]

class SimilarityIndex:
    def __init__(self, index: dict[str, Any], movies_pre: pd.DataFrame | None = None, raw_path: Path | None = None):
        self.vectorizer = index["vectorizer"]
        self.X = index["matrix"].tocsr()  # movies × words, rows L2-normalized
        self._has_word = (self.X > 0).astype(np.float32).tocsc()  # which words each movie contains
        self.meta: pd.DataFrame = index["meta"].reset_index(drop=True)
        self.vocab: np.ndarray = self.vectorizer.get_feature_names_out()
        self.title_lower: pd.Series = self.meta["title"].fillna("").astype(str).str.lower()
        self.genres: np.ndarray = self.meta["genre"].fillna("").astype(str).to_numpy()
        self.origins: np.ndarray = self.meta["origin"].fillna("").astype(str).to_numpy()
        self._attach_details(movies_pre, raw_path)

    def _attach_details(self, movies_pre: pd.DataFrame | None, raw_path: Path | None) -> None:
        meta, n = self.meta, len(self.meta)
        merged_pre: pd.DataFrame | None = None
        if movies_pre is not None and ("plot" not in meta.columns or "wiki_url" not in meta.columns):
            pre_cols = [c for c in ["title", "year", "origin", "plot", "director", "cast", "wiki_url"] if c in movies_pre.columns]
            dedup_pre = movies_pre.loc[:, pre_cols].drop_duplicates(subset=["title", "year", "origin"])
            merged_pre = meta.loc[:, ["title", "year", "origin"]].merge(dedup_pre, how="left", on=["title", "year", "origin"])

        self.full_plots: pd.Series | None
        if "plot" in meta.columns:
            self.full_plots = pd.Series(meta["plot"])
        elif movies_pre is not None and len(movies_pre) == n:
            self.full_plots = pd.Series(movies_pre["plot"])
        elif merged_pre is not None and "plot" in merged_pre.columns:
            self.full_plots = pd.Series(merged_pre["plot"]).fillna(meta["snippet"])
        else:
            self.full_plots = None

        if "wiki_url" in meta.columns:
            src, where = meta, "index"
        elif merged_pre is not None and "wiki_url" in merged_pre.columns:
            src, where = merged_pre, "processed data"
        elif raw_path is not None and raw_path.exists():
            raw = pd.read_csv(raw_path, usecols=["Title", "Release Year", "Origin/Ethnicity", "Director", "Cast", "Wiki Page"])
            raw = raw.drop_duplicates(subset=["Title", "Release Year", "Origin/Ethnicity"])
            merged = meta.loc[:, ["title", "year", "origin"]].merge(
                raw, how="left", left_on=["title", "year", "origin"], right_on=["Title", "Release Year", "Origin/Ethnicity"]
            )
            src = pd.DataFrame({"wiki_url": merged["Wiki Page"], "director": merged["Director"], "cast": merged["Cast"]})
            where = "raw dataset"
        else:
            self.wiki_urls: list[str | None] = [None] * n
            self.directors: list[str | None] = [None] * n
            self.casts: list[str | None] = [None] * n
            print("Raw dataset not found; Wikipedia links/posters disabled for similarity index.")
            return

        self.wiki_urls = _strings(src["wiki_url"])
        self.directors = _directors(src["director"]) if "director" in src.columns else [None] * n
        self.casts = _strings(src["cast"]) if "cast" in src.columns else [None] * n
        print(f"Wikipedia links loaded from {where} for {sum(u is not None for u in self.wiki_urls):,} of {n:,} movies")

    def __len__(self) -> int:
        return len(self.meta)

    def has(self, i: int) -> bool:
        return 0 <= i < len(self.meta)

    def summary(self, i: int) -> dict[str, Any]:
        return {
            "id": int(i),
            "title": str(self.meta.at[i, "title"]),
            "year": int(self.meta.at[i, "year"]),
            "origin": str(self.meta.at[i, "origin"]),
            "genre": str(self.meta.at[i, "genre"]),
            "wiki_url": self.wiki_urls[i],
        }

    def snippet(self, i: int) -> str:
        return text_or_none(self.meta.at[i, "snippet"]) or ""

    def plot(self, i: int) -> str:
        return str(self.full_plots.iat[i]) if self.full_plots is not None else str(self.meta.at[i, "snippet"])

    def vectorize(self, clean: str) -> Any:
        return self.vectorizer.transform([clean])

    def row(self, i: int) -> Any:
        return self.X[i : i + 1]

    def shared_words(self, q_vec: Any, i: int, n: int = 6) -> list[str]:
        prod = q_vec.multiply(self.X[i : i + 1]).tocsr()
        if prod.nnz == 0:
            return []
        order = prod.data.argsort()[::-1][:n]
        return [str(self.vocab[prod.indices[j]]) for j in order]

    def search(
        self, q_vec: Any, k: int, genre: str | None = None, origin: str | None = None, exclude: int | None = None
    ) -> list[dict[str, Any]]:
        sims = (self.X @ q_vec.T).toarray().ravel()  # cosine similarity with every movie
        sims[sims >= MATCH_THRESHOLD] = -1  # skip the pasted movie itself
        if exclude is not None:
            sims[exclude] = -1
        if genre:
            sims[self.genres != genre] = -1
        if origin:
            sims[self.origins != origin] = -1

        candidates = np.flatnonzero(sims > 0)
        if len(candidates) == 0:
            return []
        k = min(k, len(candidates))
        top = candidates[np.argpartition(sims[candidates], -k)[-k:]]
        top = top[np.argsort(sims[top])[::-1]]
        return [
            {
                **self.summary(int(i)),
                "snippet": self.snippet(int(i)),
                "similarity": round(float(sims[i]), 3),
                "shared_words": self.shared_words(q_vec, int(i)),
            }
            for i in top
        ]

    def find_match(self, q_vec: Any) -> dict[str, Any] | None:
        """The dataset movie this plot (or a short summary of it) describes, or None."""
        sims = (self.X @ q_vec.T).toarray().ravel()
        first, second = np.argpartition(sims, -2)[-2:][::-1] if len(sims) > 1 else (int(sims.argmax()), None)
        if second is not None and sims[second] > sims[first]:
            first, second = second, first
        i, best = int(first), float(sims[first])
        if best >= MATCH_THRESHOLD:
            return {**self.summary(i), "similarity": round(best, 3), "exact": True}

        # share of the query's word weight that each movie's plot contains
        q = q_vec.tocsr()
        weights = q.data**2
        coverage = np.asarray(self._has_word[:, q.indices] @ weights).ravel()
        runner_up = float(sims[second]) if second is not None else 0.0
        if best > 0 and int(coverage.argmax()) == i and best >= LIKELY_MATCH_RATIO * runner_up:
            return {**self.summary(i), "similarity": round(best, 3), "exact": False}
        return None

    def search_titles(self, q: str, limit: int) -> list[int]:
        starts = self.title_lower.str.startswith(q, na=False)
        contains = self.title_lower.str.contains(q, regex=False, na=False) & ~starts
        ids = list(self.meta.index[starts]) + list(self.meta.index[contains])
        return [int(i) for i in ids[:limit]]
