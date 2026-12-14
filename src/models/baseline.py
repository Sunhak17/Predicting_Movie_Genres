from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.features.text_features import make_pipeline

def make_baseline(strategy: str = "most_frequent") -> Pipeline:
    # the score any real model must beat: always predicts the most common class
    return make_pipeline(DummyClassifier(strategy=strategy))
