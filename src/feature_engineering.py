
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_FEATURES = [
    "protocol_type",
    "service",
    "flag",
]

NUMERICAL_FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]


def create_preprocessor():
    """Create a preprocessing pipeline for numerical and categorical features."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "numerical",
                StandardScaler(),
                NUMERICAL_FEATURES,
            ),
        ]
    )


if __name__ == "__main__":
    from src.data_loader import load_train_test
    from src.preprocessing import prepare_dataset

    train_df, test_df = load_train_test()

    train_df = prepare_dataset(train_df)
    test_df = prepare_dataset(test_df)

    X_train = train_df.drop(columns=["label", "attack_category"])
    X_test = test_df.drop(columns=["label", "attack_category"])

    preprocessor = create_preprocessor()

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    print("Encoded training shape:", X_train_encoded.shape)
    print("Encoded testing shape:", X_test_encoded.shape)
    print("Number of encoded features:", X_train_encoded.shape[1])
