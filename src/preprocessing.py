
import pandas as pd


ATTACK_CATEGORIES = {
    "normal": "Normal",

    # Denial of Service attacks
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "mailbomb": "DoS",
    "apache2": "DoS",
    "udpstorm": "DoS",
    "processtable": "DoS",
    "worm": "DoS",

    # Probe attacks
    "satan": "Probe",
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "mscan": "Probe",
    "saint": "Probe",

    # Remote-to-Local attacks
    "guess_passwd": "R2L",
    "ftp_write": "R2L",
    "imap": "R2L",
    "phf": "R2L",
    "multihop": "R2L",
    "warezmaster": "R2L",
    "warezclient": "R2L",
    "spy": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "snmpguess": "R2L",
    "snmpgetattack": "R2L",
    "httptunnel": "R2L",
    "sendmail": "R2L",
    "named": "R2L",

    # User-to-Root attacks
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "rootkit": "U2R",
    "perl": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
    "ps": "U2R",
}


def add_attack_category(df: pd.DataFrame) -> pd.DataFrame:
    """Map individual attack names to their broader categories."""
    df = df.copy()

    df["label"] = df["label"].str.strip().str.lower()

    df["attack_category"] = df["label"].map(ATTACK_CATEGORIES)

    unknown_labels = df.loc[
        df["attack_category"].isna(), "label"
    ].unique()

    if len(unknown_labels) > 0:
        raise ValueError(
            f"Unknown attack labels found: {unknown_labels}"
        )

    return df


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Add attack categories and remove the difficulty column."""
    df = add_attack_category(df)

    df = df.drop(columns=["difficulty_level"])

    return df


if __name__ == "__main__":
    from src.data_loader import load_train_test

    train_df, test_df = load_train_test()

    train_df = prepare_dataset(train_df)
    test_df = prepare_dataset(test_df)

    print("Training category distribution:")
    print(train_df["attack_category"].value_counts())

    print("\nTesting category distribution:")
    print(test_df["attack_category"].value_counts())

    print("\nTraining shape:", train_df.shape)
    print("Testing shape:", test_df.shape)
