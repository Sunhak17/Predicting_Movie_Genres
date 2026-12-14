from src.data.split import split_train_test
from src.data.validation import leakage_report

def test_split_is_stratified(sample_df):
    train, test = split_train_test(sample_df, "genre", test_size=0.3)
    assert len(test) == 9
    assert test["genre"].value_counts().tolist() == [3, 3, 3]

def test_split_is_reproducible(sample_df):
    a, _ = split_train_test(sample_df, "genre")
    b, _ = split_train_test(sample_df, "genre")
    assert a.index.tolist() == b.index.tolist()

def test_split_has_no_overlap(sample_df):
    train, test = split_train_test(sample_df, "genre")
    assert set(train.index).isdisjoint(test.index)
    assert leakage_report(train, test, "plot")["test rows also in train"] == 0
