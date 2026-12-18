
from pathlib import Path

import joblib
import pandas as pd

from src.features import FEATURE_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "intrusion_detector.pkl"

INPUT_FEATURES = FEATURE_NAMES[:41]


def load_model():
    """Load the trained intrusion detection pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python -m src.train first."
        )

    return joblib.load(MODEL_PATH)


def predict_attack(features: dict) -> dict:
    """
    Predict the attack category for one network connection.

    Args:
        features: Dictionary containing all 41 NSL-KDD input features.

    Returns:
        Dictionary containing the predicted category and traffic status.
    """
    missing_features = [
        feature for feature in INPUT_FEATURES
        if feature not in features
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    input_df = pd.DataFrame(
        [features],
        columns=INPUT_FEATURES,
    )

    model = load_model()
    prediction = model.predict(input_df)[0]

    status = (
        "Normal Traffic"
        if prediction == "Normal"
        else "Potential Intrusion"
    )

    return {
        "predicted_category": prediction,
        "status": status,
    }


if __name__ == "__main__":
    from src.data_loader import load_train_test
    from src.preprocessing import prepare_dataset

    # Use one testing record as a demonstration input.
    _, test_df = load_train_test()
    test_df = prepare_dataset(test_df)

    sample_features = (
        test_df.drop(columns=["label", "attack_category"])
        .iloc[0]
        .to_dict()
    )

    result = predict_attack(sample_features)

    print("NSL-KDD Intrusion Detection")
    print("---------------------------")
    print("Predicted category:", result["predicted_category"])
    print("Traffic status:", result["status"])
    print("Actual category:", test_df.iloc[0]["attack_category"])
