from src.features.text_features import TFIDF_PARAMS, make_pipeline, make_tfidf

def test_make_tfidf_uses_defaults_and_overrides():
    v = make_tfidf(min_df=1)
    assert v.min_df == 1
    assert v.max_features == TFIDF_PARAMS["max_features"]

def test_make_pipeline_has_tfidf_then_classifier():
    from sklearn.linear_model import LogisticRegression

    pipe = make_pipeline(LogisticRegression())
    assert list(pipe.named_steps) == ["tfidf", "clf"]
