
from src.data_loader import load_train_test


def test_load_train_test():
    train_df, test_df = load_train_test()

    assert len(train_df) == 125973
    assert len(test_df) == 22544

    assert train_df.shape[1] == 43
    assert test_df.shape[1] == 43

    assert "label" in train_df.columns
    assert "difficulty_level" in train_df.columns
