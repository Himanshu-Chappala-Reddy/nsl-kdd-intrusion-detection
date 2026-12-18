
from src.data_loader import load_train_test
from src.preprocessing import prepare_dataset
from src.predict import predict_attack


def test_prediction_returns_valid_category():
    _, test_df = load_train_test()
    test_df = prepare_dataset(test_df)

    sample = (
        test_df.drop(columns=["label", "attack_category"])
        .iloc[0]
        .to_dict()
    )

    result = predict_attack(sample)

    assert result["predicted_category"] in [
        "Normal", "DoS", "Probe", "R2L", "U2R"
    ]

    assert result["status"] in [
        "Normal Traffic", "Potential Intrusion"
    ]
