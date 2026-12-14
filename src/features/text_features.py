from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

# chosen in notebook 04_nlp_features (max_features is tuned again in 05_model_training)
TFIDF_PARAMS: dict[str, Any] = {"max_features": 10_000, "min_df": 5, "max_df": 0.8, "sublinear_tf": True}

def make_tfidf(**overrides: Any) -> TfidfVectorizer:
    return TfidfVectorizer(**{**TFIDF_PARAMS, **overrides})

def make_pipeline(clf: Any, **tfidf_overrides: Any) -> Pipeline:
    return Pipeline([("tfidf", make_tfidf(**tfidf_overrides)), ("clf", clf)])

def top_terms_per_class(X: Any, labels: Iterable[Any], vocab: np.ndarray, n: int = 12) -> pd.DataFrame:
    # highest mean TF-IDF words per class (no model needed)
    labels = np.asarray(list(labels))
    rows = {}
    for c in pd.Series(labels).value_counts().index:
        mean_scores = np.asarray(X[labels == c].mean(axis=0)).ravel()
        rows[c] = ", ".join(vocab[mean_scores.argsort()[::-1][:n]])
    return pd.DataFrame.from_dict(rows, orient="index", columns=[f"top {n} TF-IDF words"])
