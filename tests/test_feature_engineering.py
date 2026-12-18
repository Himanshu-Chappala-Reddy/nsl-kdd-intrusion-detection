
from src.data_loader import load_train_test
from src.preprocessing import prepare_dataset
from src.feature_engineering import create_preprocessor


def test_encoded_train_and_test_have_same_features():
    train_df, test_df = load_train_test()

    train_df = prepare_dataset(train_df)
    test_df = prepare_dataset(test_df)

    X_train = train_df.drop(
        columns=["label", "attack_category"]
    )
    X_test = test_df.drop(
        columns=["label", "attack_category"]
    )

    preprocessor = create_preprocessor()

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    assert X_train_encoded.shape[1] == X_test_encoded.shape[1]
    assert X_train_encoded.shape[1] == 122
