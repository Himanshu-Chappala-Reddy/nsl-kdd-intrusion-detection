
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from src.data_loader import load_train_test
from src.preprocessing import prepare_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "intrusion_detector.pkl"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading saved model...")

    model = joblib.load(MODEL_PATH)

    _, test_df = load_train_test()
    test_df = prepare_dataset(test_df)

    X_test = test_df.drop(
        columns=["label", "attack_category"]
    )
    y_test = test_df["attack_category"]

    print("Generating predictions...")

    predictions = model.predict(X_test)

    labels = ["Normal", "DoS", "Probe", "R2L", "U2R"]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    print("\nConfusion Matrix:")
    print(matrix)

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0,
    )

    print("\nClassification Report:")
    print(report)

    # Save confusion matrix
    plt.figure(figsize=(9, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )

    plt.title("NSL-KDD Intrusion Detection Confusion Matrix")
    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")
    plt.tight_layout()

    figure_path = FIGURE_DIR / "confusion_matrix.png"
    plt.savefig(figure_path, dpi=300)
    plt.close()

    # Save classification report
    report_path = METRICS_DIR / "classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    print("\nSaved confusion matrix to:", figure_path)
    print("Saved classification report to:", report_path)


if __name__ == "__main__":
    main()
