
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import load_train_test
from src.preprocessing import prepare_dataset
from src.feature_engineering import create_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading NSL-KDD datasets...")

    train_df, test_df = load_train_test()

    train_df = prepare_dataset(train_df)
    test_df = prepare_dataset(test_df)

    X_train = train_df.drop(columns=["label", "attack_category"])
    y_train = train_df["attack_category"]

    X_test = test_df.drop(columns=["label", "attack_category"])
    y_test = test_df["attack_category"]

    models = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    results = {}
    best_model = None
    best_model_name = None
    best_f1 = -1

    for name, classifier in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier),
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        print(f"\n{name} Results")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1-score: {macro_f1:.4f}")

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        results[name] = {
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
        }

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_model = pipeline
            best_model_name = name

    model_path = MODEL_DIR / "intrusion_detector.pkl"
    joblib.dump(best_model, model_path)

    results["best_model"] = best_model_name

    results_path = RESULTS_DIR / "model_comparison.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nBest model:", best_model_name)
    print("Saved model to:", model_path)
    print("Saved comparison to:", results_path)


if __name__ == "__main__":
    main()
