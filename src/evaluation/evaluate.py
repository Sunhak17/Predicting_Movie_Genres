from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics

def compare_models(models: dict[str, dict[str, Any]], X_test: Any, y_test: Any) -> pd.DataFrame:
    rows = [
        {"model": name, **classification_metrics(y_test, info["model"].predict(X_test)), "CV F1 (macro)": info["cv_f1_macro"]}
        for name, info in models.items()
    ]
    return pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False).reset_index(drop=True)

def plot_confusion_matrix(cm: np.ndarray, cm_pct: np.ndarray, labels: Any, title: str,
                          axis_name: str = "genre", cmap: Any = "Blues", ink: str = "#0b0b0b") -> None:
    labels = list(labels)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm_pct, cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cm_pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cm_pct[i, j] > 55 else ink)
    ax.set_xlabel(f"Predicted {axis_name}")
    ax.set_ylabel(f"True {axis_name}")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.75, label=f"% of true {axis_name}")
    plt.tight_layout()
    plt.show()

def top_k_neighbors(X_query: Any, X_index: Any, k: int = 5, batch: int = 500) -> np.ndarray:
    neighbors = np.zeros((X_query.shape[0], k), dtype=int)
    for start in range(0, X_query.shape[0], batch):
        sims = (X_query[start:start + batch] @ X_index.T).toarray()
        neighbors[start:start + batch] = np.argpartition(sims, -k, axis=1)[:, -k:]
    return neighbors
