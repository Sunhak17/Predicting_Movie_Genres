import pandas as pd
from sklearn.pipeline import Pipeline

# words with the largest model weight per class (linear models)
def top_words_per_class(model: Pipeline, n: int = 12) -> pd.DataFrame:
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    clf = model.named_steps["clf"]
    rows = {c: ", ".join(vocab[clf.coef_[i].argsort()[::-1][:n]]) for i, c in enumerate(clf.classes_)}
    return pd.DataFrame.from_dict(rows, orient="index", columns=[f"top {n} words"])
