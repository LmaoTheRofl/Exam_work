from pathlib import Path

import pandas as pd
import pytest

from exam_work.config import Config


@pytest.fixture
def passengers() -> pd.DataFrame:
    """Возвращает тестовые данные пассажиров с пропусками."""
    return pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5, 6, 7, 8],
            "Survived": [0, 1, 1, 0, 1, 0, 1, 0],
            "Pclass": [3, 1, 2, 3, 1, 2, 1, 3],
            "Name": [
                "Passenger A",
                "Passenger B",
                "Passenger C",
                "Passenger D",
                "Passenger E",
                "Passenger F",
                "Passenger G",
                "Passenger H",
            ],
            "Sex": [
                "male",
                "female",
                "female",
                "male",
                "female",
                "male",
                "female",
                "male",
            ],
            "Age": [22, 38, None, 35, 28, 54, 19, 40],
            "SibSp": [1, 1, 0, 0, 1, 0, 0, 2],
            "Parch": [0, 0, 0, 0, 1, 0, 1, 0],
            "Ticket": ["A1", "B2", "C3", "A1", "B2", "C3", "D4", "A1"],
            "Fare": [7.25, 71.28, 13.0, None, 53.1, 26.0, 80.0, 8.05],
            "Cabin": ["C1", "C2", None, None, "C2", "C1", "C3", None],
            "Embarked": ["S", "C", "S", "S", "C", "Q", "C", None],
        }
    )


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Создаёт конфигурацию для изолированного тестирования."""
    return Config(
        data_dir=tmp_path / "data",
        submission_path=tmp_path / "outputs" / "submission.csv",
        test_size=0.25,
        random_state=15,
        categorical_columns=["Ticket", "Cabin", "Embarked"],
        categorical_strategy="most_frequent",
        n_neighbors=5,
        max_iter=100,
        cmap="viridis",
    )
