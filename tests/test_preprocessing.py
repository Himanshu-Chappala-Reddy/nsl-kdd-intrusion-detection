
import pandas as pd

from src.preprocessing import (
    add_attack_category,
    prepare_dataset,
)


def test_attack_category_mapping():
    df = pd.DataFrame({
        "label": [
            "normal",
            "neptune",
            "ipsweep",
            "guess_passwd",
            "buffer_overflow",
        ],
        "difficulty_level": [0, 1, 2, 3, 4],
    })

    result = add_attack_category(df)

    assert result["attack_category"].tolist() == [
        "Normal",
        "DoS",
        "Probe",
        "R2L",
        "U2R",
    ]


def test_prepare_dataset_removes_difficulty():
    df = pd.DataFrame({
        "label": ["normal", "neptune"],
        "difficulty_level": [0, 1],
    })

    result = prepare_dataset(df)

    assert "attack_category" in result.columns
    assert "difficulty_level" not in result.columns


def test_unknown_attack_raises_error():
    df = pd.DataFrame({
        "label": ["unknown_attack"],
        "difficulty_level": [0],
    })

    try:
        add_attack_category(df)
        assert False, "Expected ValueError for unknown attack"
    except ValueError:
        pass
