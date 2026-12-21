from pathlib import Path

import pandas as pd


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    template = pd.read_csv(data_dir / "gender_submission.csv")
    if not test["PassengerId"].equals(template["PassengerId"]):
        raise ValueError(
            "PassengerId mismatch between test.csv and gender_submission.csv"
        )
    return train, test, template


def prepare_features(passengers: pd.DataFrame) -> pd.DataFrame:
    features = passengers.drop(
        columns=["PassengerId", "Name", "Survived"], errors="ignore"
    )
    features["Sex"] = features["Sex"].map({"male": 1, "female": 0})
    return features


def save_submission(template: pd.DataFrame, predictions, path: Path) -> None:
    submission = template[["PassengerId"]].copy()
    submission["Survived"] = predictions
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False)
