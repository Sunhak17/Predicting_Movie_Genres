import time
from typing import Any

import numpy as np
from sklearn.model_selection import GridSearchCV

from src.evaluation.metrics import ranks, retrieval_metrics
from src.features.text_features import make_pipeline

def tune_models(models: dict[str, tuple[Any, dict, dict]], X: Any, y: Any, cv: Any, scoring: Any,
                shared_grid: dict | None = None, refit: str = "f1_macro", n_jobs: int = 4) -> tuple[dict, list[dict]]:
    searches, rows = {}, []
    for name, (clf, grid, fit_params) in models.items():
        start = time.time()
        search = GridSearchCV(make_pipeline(clf), param_grid={**(shared_grid or {}), **grid},
                              cv=cv, scoring=scoring, refit=refit, n_jobs=n_jobs)
        search.fit(X, y, **fit_params)
        searches[name] = search

        best, res = search.best_index_, search.cv_results_
        rows.append({
            "model": name,
            "best params": {k.split("__")[1]: v for k, v in search.best_params_.items()},
            "CV macro-F1": res[f"mean_test_{refit}"][best],
            "± std": res[f"std_test_{refit}"][best],
            "CV accuracy": res["mean_test_accuracy"][best] if "mean_test_accuracy" in res else None,
            "time (s)": round(time.time() - start, 1),
        })
        print(f"{name:<20} macro-F1 = {res[f'mean_test_{refit}'][best]:.3f}   {search.best_params_}")
    return searches, rows

def pick_best(searches: dict[str, GridSearchCV]) -> tuple[str, Any]:
    name = max(searches, key=lambda n: searches[n].best_score_)
    return name, searches[name].best_estimator_

def tune_hybrid_weight(T: np.ndarray, E: np.ndarray, true_ids: np.ndarray,
                       weights: np.ndarray | None = None) -> tuple[float, list[float]]:
    weights = np.round(np.linspace(0, 1, 11), 1) if weights is None else weights
    mrr = [retrieval_metrics(ranks(w * E + (1 - w) * T, true_ids))["MRR"] for w in weights]
    return float(weights[int(np.argmax(mrr))]), mrr

def confidence_thresholds(pos_top1: np.ndarray, pos_correct: np.ndarray, pos_in_top5: np.ndarray,
                          neg_top1: np.ndarray, precision: float = 0.9, keep: float = 0.9,
                          min_support: int = 3) -> tuple[float, float]:
    scores = np.r_[pos_top1, neg_top1]
    right = np.r_[pos_correct, np.zeros(len(neg_top1), dtype=bool)]
    high = float(scores.max()) + 1e-6
    for t in np.sort(np.unique(scores)):
        above = scores >= t
        if above.sum() >= min_support and right[above].mean() >= precision:
            high = float(t)
            break
    low = float(np.quantile(pos_top1[pos_in_top5], 1 - keep)) if pos_in_top5.any() else high
    return high, min(low, high)
