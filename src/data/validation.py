from typing import Iterable

import pandas as pd

def check_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

def null_report(df: pd.DataFrame) -> pd.DataFrame:
    # missing values per column, including empty strings and "unknown"
    text = df.select_dtypes(include="object")
    placeholders = text.apply(lambda s: s.astype(str).str.strip().str.lower().isin(["", "unknown", "nan"])).sum()
    report = pd.DataFrame({"NaN": df.isna().sum(), "placeholder": placeholders}).fillna(0).astype(int)
    report["total"] = report["NaN"] + report["placeholder"]
    return report[report["total"] > 0].sort_values("total", ascending=False)

def leakage_report(train_df: pd.DataFrame, test_df: pd.DataFrame, col: str = "plot_clean") -> dict[str, int]:
    # identical texts in both train and test inflate the test score
    shared = set(train_df[col].dropna()) & set(test_df[col].dropna())
    return {"test rows": len(test_df), "test rows also in train": int(test_df[col].isin(shared).sum())}
