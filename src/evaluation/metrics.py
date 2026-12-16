from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.data.preprocess import origin_group

def classification_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision (macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall (macro)": recall_score(y_true, y_pred, average="macro"),
        "F1 (macro)": f1_score(y_true, y_pred, average="macro"),
        "F1 (weighted)": f1_score(y_true, y_pred, average="weighted"),
    }

def multilabel_metrics(Y_true: np.ndarray, Y_shown: np.ndarray) -> dict[str, float]:
    Y_true, Y_shown = np.asarray(Y_true).astype(bool), np.asarray(Y_shown).astype(bool)
    return {
        "genres shown per movie": Y_shown.sum(1).mean(),
        "at least one shown is right": ((Y_true & Y_shown).sum(1) > 0).mean(),
        "all shown are right": ((Y_shown & ~Y_true).sum(1) == 0).mean(),
        "F1 (samples)": f1_score(Y_true, Y_shown, average="samples", zero_division=0),
        "F1 (macro)": f1_score(Y_true, Y_shown, average="macro", zero_division=0),
    }

def neighbor_agreement(neighbors: np.ndarray, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, float]:
    k = neighbors.shape[1]
    tr = {c: train_df[c].to_numpy() for c in ["genre", "origin", "year"]}
    te = {c: test_df[c].to_numpy() for c in ["genre", "origin", "year"]}
    tr_ind, te_ind = train_df["origin"].map(origin_group).to_numpy(), test_df["origin"].map(origin_group).to_numpy()
    out = {
        f"genre agreement@{k}": (tr["genre"][neighbors] == te["genre"][:, None]).mean(),
    }
    if "genres" in train_df.columns and "genres" in test_df.columns:
        tr_sets = train_df["genres"].fillna("").str.split("|").map(set).to_numpy()
        te_sets = test_df["genres"].fillna("").str.split("|").map(set).to_numpy()
        out[f"any shared genre@{k}"] = np.mean([[bool(tr_sets[j] & te_sets[i]) for j in row]
                                                 for i, row in enumerate(neighbors)])
    out[f"origin agreement@{k} (label)"] = (tr["origin"][neighbors] == te["origin"][:, None]).mean()
    out[f"origin agreement@{k} (industry)"] = (tr_ind[neighbors] == te_ind[:, None]).mean()
    out["mean year difference"] = np.abs(tr["year"][neighbors] - te["year"][:, None]).mean()
    return out

def ranks(S: np.ndarray, true_ids: np.ndarray) -> np.ndarray:
    true_scores = S[np.arange(len(true_ids)), true_ids]
    return (S > true_scores[:, None]).sum(axis=1) + 1

def retrieval_metrics(r: np.ndarray) -> dict[str, float]:
    r = np.asarray(r)
    return {"Recall@1": (r == 1).mean(), "Recall@5": (r <= 5).mean(), "MRR": (1 / r).mean()}
