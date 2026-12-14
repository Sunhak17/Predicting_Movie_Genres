import pandas as pd
from sklearn.model_selection import train_test_split

def split_train_test(df: pd.DataFrame, label_col: str, test_size: float = 0.2,
                     random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    # seeded, stratified split: every class keeps the same share in train and test
    train_df, test_df = train_test_split(df, test_size=test_size, stratify=df[label_col], random_state=random_state)
    return train_df, test_df
