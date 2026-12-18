
from pathlib import Path

import pandas as pd

from src.features import FEATURE_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TRAIN_PATH = RAW_DATA_DIR / "KDDTrain+.txt"
TEST_PATH = RAW_DATA_DIR / "KDDTest+.txt"


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load an NSL-KDD dataset file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(
        file_path,
        header=None,
        names=FEATURE_NAMES,
    )

    return df


def load_train_test():
    """Load the official NSL-KDD training and testing datasets."""
    train_df = load_dataset(TRAIN_PATH)
    test_df = load_dataset(TEST_PATH)

    return train_df, test_df


if __name__ == "__main__":
    train_df, test_df = load_train_test()

    print("Training dataset shape:", train_df.shape)
    print("Testing dataset shape:", test_df.shape)

    print("\nTraining labels:")
    print(train_df["label"].value_counts().head(10))

    print("\nTesting labels:")
    print(test_df["label"].value_counts().head(10))
