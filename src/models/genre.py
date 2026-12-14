from typing import Any

import numpy as np

# multi-label genre: which genres to show for one movie
THRESHOLD = 0.6   # show a genre when its score is at least this (tuned by CV in 05_model_training)
MAX_GENRES = 3

def pick_genres(probs: np.ndarray, threshold: float = THRESHOLD, max_genres: int = MAX_GENRES) -> list[int]:
    # best genre always, plus up to max_genres - 1 more with score >= threshold
    order = np.argsort(probs)[::-1][:max_genres]
    keep = [int(i) for i in order if probs[i] >= threshold]
    return keep or [int(order[0])]

def pick_genres_matrix(P: np.ndarray, threshold: float = THRESHOLD, max_genres: int = MAX_GENRES) -> np.ndarray:
    # 0/1 matrix (movies x genres) of the genres shown for each movie
    Y = np.zeros(P.shape, dtype=int)
    for i, row in enumerate(P):
        Y[i, pick_genres(row, threshold, max_genres)] = 1
    return Y

# genre classifier: single-label (one genre) or multi-label (up to MAX_GENRES genres)
class GenreClassifier:
    def __init__(self, pipeline: Any, label_encoder: Any = None, all_models: dict[str, Any] | None = None, *,
                 classes: list[str] | None = None, threshold: float = THRESHOLD, max_genres: int = MAX_GENRES,
                 name: str | None = None, cv_f1: float | None = None):
        self.pipeline = pipeline
        self.tfidf = pipeline.named_steps["tfidf"]
        self.clf = pipeline.named_steps["clf"]
        self.vocab: np.ndarray = self.tfidf.get_feature_names_out()
        self.multi_label = classes is not None

        if self.multi_label:
            self.class_names: np.ndarray = np.asarray(classes)
            self.threshold, self.max_genres = float(threshold), int(max_genres)
            self.name = name or "Logistic Regression (one per genre)"
            self.cv_f1 = cv_f1
            return

        self.class_names = label_encoder.inverse_transform(self.clf.classes_)  # genre per model output
        self.threshold, self.max_genres = 0.0, 1
        if all_models:
            self.name = max(all_models, key=lambda n: all_models[n]["cv_f1_macro"])
            self.cv_f1 = float(all_models[self.name]["cv_f1_macro"])
        else:
            self.name, self.cv_f1 = type(self.clf).__name__, None

    @classmethod
    def from_multilabel(cls, saved: dict[str, Any]) -> "GenreClassifier":
        # saved by 05_model_training: {"pipeline", "classes", "threshold", "max_genres", "name", "cv_f1_macro"}
        return cls(saved["pipeline"], classes=list(saved["classes"]), threshold=saved["threshold"],
                   max_genres=saved["max_genres"], name=saved.get("name"), cv_f1=saved.get("cv_f1_macro"))

    def known_words(self, clean: str) -> int:
        return int(self.tfidf.transform([clean]).nnz) if clean else 0

    def scores(self, clean: str) -> tuple[np.ndarray, str]:
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([clean])[0]
            return probs, "probability per genre" if self.multi_label else "probability"
        # Linear SVM has no probabilities: softmax its decision values into a relative score
        d = self.pipeline.decision_function([clean])[0]
        e = np.exp(d - d.max())
        return e / e.sum(), "relative score"

    def _word_weights(self, class_idx: int, idx: np.ndarray) -> np.ndarray | None:
        if self.multi_label:  # one yes/no model per genre
            coef = getattr(self.clf.estimators_[class_idx], "coef_", None)
            return None if coef is None else coef[0][idx]
        if hasattr(self.clf, "coef_"):
            return self.clf.coef_[class_idx][idx]
        if hasattr(self.clf, "feature_log_prob_"):  # Naive Bayes
            logp = self.clf.feature_log_prob_[:, idx]
            return logp[class_idx] - logp.mean(axis=0)
        return None

    def key_words(self, clean: str, class_idx: int, n: int = 10) -> list[dict[str, Any]]:
        x = self.tfidf.transform([clean])
        weights = self._word_weights(class_idx, x.indices)
        if weights is None:
            return []
        contrib = x.data * weights
        order = contrib.argsort()[::-1][:n]
        return [
            {"word": str(self.vocab[x.indices[i]]), "weight": round(float(contrib[i]), 4)}
            for i in order
            if contrib[i] > 0
        ]

    def predict(self, clean: str) -> dict[str, Any]:
        probs, score_type = self.scores(clean)
        shown = pick_genres(probs, self.threshold, self.max_genres)
        order = probs.argsort()[::-1]
        return {
            "genre": str(self.class_names[shown[0]]),
            "genres": [{"genre": str(self.class_names[i]), "score": round(float(probs[i]), 4)} for i in shown],
            "multi_label": self.multi_label,
            "score_type": score_type,
            "scores": [{"genre": str(self.class_names[i]), "score": round(float(probs[i]), 4)} for i in order],
            "key_words": self.key_words(clean, shown[0]),
        }
