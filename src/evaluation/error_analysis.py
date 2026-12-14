from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

def confusion_percent(y_true: Any, y_pred: Any, labels: Any = None) -> tuple[np.ndarray, np.ndarray]:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return cm, cm / cm.sum(axis=1, keepdims=True) * 100

def top_confusions(cm: np.ndarray, cm_pct: np.ndarray, labels: Any, n: int = 12, axis_name: str = "genre") -> pd.DataFrame:
    labels = list(labels)
    pairs = [
        {f"true {axis_name}": labels[i], "predicted as": labels[j], "movies": cm[i, j],
         f"% of true {axis_name}": round(cm_pct[i, j], 1)}
        for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0
    ]
    return pd.DataFrame(pairs).sort_values("movies", ascending=False).head(n).reset_index(drop=True)
