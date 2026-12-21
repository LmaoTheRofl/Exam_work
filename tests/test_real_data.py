from pathlib import Path

import pandas as pd
import pytest

from exam_work.config import load_config
from exam_work.data import load_data, prepare_features, save_submission
from exam_work.model import fit_model

pytestmark = pytest.mark.real_data


@pytest.fixture(scope="module")
def real_config():
    """Загрузка конфигурации проекта."""
    return load_config(Path("config.toml"))


@pytest.fixture(scope="module")
def real_data(real_config):
    """Загрузка локального датасета Titanic."""
    files = ["train.csv", "test.csv", "gender_submission.csv"]

    if not all((real_config.data_dir / file).is_file() for file in files):
        pytest.skip("Локальный датасет Titanic отсутствует")

    return load_data(real_config.data_dir)


def test_dataset_columns(real_data):
    """Проверка структуры датасета."""
    train, test, _ = real_data

    required = {
        "PassengerId",
        "Pclass",
        "Name",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Ticket",
        "Fare",
        "Cabin",
        "Embarked",
    }

    assert required.issubset(train.columns)
    assert required.issubset(test.columns)
    assert "Survived" in train.columns
    assert "Survived" not in test.columns


def test_dataset_size(real_data):
    """Проверка размера исходного датасета."""
    train, test, template = real_data

    assert len(train) == 891
    assert len(test) == 418
    assert len(template) == 418


def test_passenger_ids(real_data):
    """Проверка идентификаторов пассажиров."""
    train, test, template = real_data

    assert train["PassengerId"].notna().all()
    assert test["PassengerId"].notna().all()
    assert train["PassengerId"].is_unique
    assert test["PassengerId"].is_unique
    assert set(train["PassengerId"]).isdisjoint(test["PassengerId"])
    assert test["PassengerId"].equals(template["PassengerId"])


def test_target_values(real_data):
    """Проверка целевой переменной."""
    train, _, _ = real_data

    assert train["Survived"].notna().all()
    assert set(train["Survived"]) == {0, 1}


def test_real_pipeline(real_data, real_config, tmp_path):
    """Обучение модели и сохранение предсказаний."""
    train, test, template = real_data

    x_train = prepare_features(train)
    y_train = train["Survived"]
    x_test = prepare_features(test)

    model = fit_model(x_train, y_train, real_config)
    predictions = model.predict(x_test)

    assert len(predictions) == len(test)
    assert set(predictions).issubset({0, 1})

    output = tmp_path / "submission.csv"
    save_submission(template, predictions, output)

    assert output.is_file()

    submission = pd.read_csv(output)

    assert list(submission.columns) == ["PassengerId", "Survived"]
    assert len(submission) == 418
    assert submission["PassengerId"].equals(test["PassengerId"])
    assert submission["Survived"].isin([0, 1]).all()
