import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from src.data.preprocess import clean_plot, preprocess
from src.evaluation.metrics import multilabel_metrics
from src.features.text_features import make_pipeline
from src.models.genre import GenreClassifier, pick_genres, pick_genres_matrix

def test_pick_genres_threshold_and_max():
    probs = np.array([0.9, 0.1, 0.7, 0.65, 0.62])
    assert pick_genres(probs, threshold=0.6, max_genres=3) == [0, 2, 3]  # at most 3, best first
    assert pick_genres(probs, threshold=0.8, max_genres=3) == [0]

def test_pick_genres_always_shows_one():
    assert pick_genres(np.array([0.2, 0.3, 0.1]), threshold=0.6) == [1]

def test_pick_genres_matrix_and_metrics():
    P = np.array([[0.9, 0.7, 0.1], [0.2, 0.3, 0.8]])
    Y_shown = pick_genres_matrix(P, threshold=0.6, max_genres=3)
    assert Y_shown.tolist() == [[1, 1, 0], [0, 0, 1]]
    m = multilabel_metrics(np.array([[1, 0, 0], [0, 1, 0]]), Y_shown)
    assert m["at least one shown is right"] == 0.5
    assert m["genres shown per movie"] == 1.5

def test_multilabel_classifier_predicts_several_genres(sample_df):
    df = sample_df.copy()
    df["plot_clean"] = df["plot"].map(clean_plot).map(preprocess)
    # give every comedy a second genre so "romance" is learned as an extra label
    labels = [[g, "romance"] if g == "comedy" else [g] for g in df["genre"]]
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(labels)
    pipe = make_pipeline(OneVsRestClassifier(LogisticRegression(max_iter=1000)), min_df=1).fit(df["plot_clean"], Y)

    clf = GenreClassifier.from_multilabel({"pipeline": pipe, "classes": list(mlb.classes_),
                                           "threshold": 0.5, "max_genres": 3})
    comedy_plot = df.loc[df["genre"] == "comedy", "plot"].iloc[0]
    result = clf.predict(preprocess(comedy_plot))
    shown = {g["genre"] for g in result["genres"]}
    assert result["multi_label"] is True
    assert {"comedy", "romance"} <= shown
    assert result["genre"] in shown
    assert len(result["scores"]) == len(mlb.classes_)
    assert result["key_words"]
