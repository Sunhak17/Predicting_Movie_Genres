from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from src.data.preprocess import clean_plot, preprocess
from src.data.split import split_train_test
from src.evaluation.metrics import classification_metrics
from src.features.text_features import make_pipeline
from src.models.genre import GenreClassifier

def test_clean_train_predict_end_to_end(sample_df):
    # same steps as notebooks 02 -> 04 -> 05, on a tiny dataset
    df = sample_df.copy()
    df["plot_clean"] = df["plot"].map(clean_plot).map(preprocess)
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["genre"])
    train, test = split_train_test(df, "label")

    model = make_pipeline(LogisticRegression(max_iter=1000), min_df=1).fit(train["plot_clean"], train["label"])
    metrics = classification_metrics(test["label"], model.predict(test["plot_clean"]))
    assert metrics["accuracy"] >= 0.8  # the 3 genres use clearly different words

    clf = GenreClassifier(model, le)
    result = clf.predict(preprocess("The sheriff rode into town to stop the outlaw bandits at the saloon."))
    assert result["genre"] == "western"
    assert len(result["scores"]) == 3
    assert result["key_words"]
