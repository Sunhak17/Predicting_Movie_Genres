from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

TFIDF_PARAMS: dict[str, Any] = {
    "max_features": 50_000,
    "ngram_range": (1, 2),
    "min_df": 5,
    "max_df": 0.8,
    "sublinear_tf": True,
}

def make_tfidf(**overrides: Any) -> TfidfVectorizer:
    return TfidfVectorizer(**{**TFIDF_PARAMS, **overrides})

def make_pipeline(clf: Any, **tfidf_overrides: Any) -> Pipeline:
    return Pipeline([("tfidf", make_tfidf(**tfidf_overrides)), ("clf", clf)])

def top_terms_per_class(X: Any, labels: Iterable[Any], vocab: np.ndarray, n: int = 12) -> pd.DataFrame:
    labels = np.asarray(list(labels))
    rows = {}
    for c in pd.Series(labels).value_counts().index:
        mean_scores = np.asarray(X[labels == c].mean(axis=0)).ravel()
        rows[c] = ", ".join(vocab[mean_scores.argsort()[::-1][:n]])
    return pd.DataFrame.from_dict(rows, orient="index", columns=[f"top {n} TF-IDF words"])
