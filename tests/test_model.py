import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from exam_work.config import Config
from exam_work.data import prepare_features
from exam_work.model import build_model


def test_remove_unused_columns(passengers: pd.DataFrame) -> None:
    """Проверяет удаление служебных столбцов и целевой переменной."""
    features = prepare_features(passengers)

    assert "PassengerId" not in features.columns
    assert "Name" not in features.columns
    assert "Survived" not in features.columns


def test_encode_sex(passengers: pd.DataFrame) -> None:
    """Проверяет правильность кодирования пола пассажиров."""
    features = prepare_features(passengers)

    assert features["Sex"].tolist() == [1, 0, 0, 1, 0, 1, 0, 1]


def test_preserve_input_data(passengers: pd.DataFrame) -> None:
    """Проверяет, что исходный DataFrame не изменяется."""
    original = passengers.copy(deep=True)

    prepare_features(passengers)

    pd.testing.assert_frame_equal(passengers, original)


def test_preserve_row_count(passengers: pd.DataFrame) -> None:
    """Проверяет сохранение количества пассажиров."""
    features = prepare_features(passengers)

    assert len(features) == len(passengers)


def test_preserve_missing_values(passengers: pd.DataFrame) -> None:
    """Проверяет сохранение пропусков до этапа импутации."""
    features = prepare_features(passengers)

    for column in ["Age", "Fare", "Cabin", "Embarked"]:
        assert features[column].isna().sum() == passengers[column].isna().sum()


def test_prepare_test_data(passengers: pd.DataFrame) -> None:
    """Проверяет формирование признаков без целевой переменной."""
    test_data = passengers.drop(columns=["Survived"])

    train_features = prepare_features(passengers)
    test_features = prepare_features(test_data)

    pd.testing.assert_frame_equal(train_features, test_features)


def test_build_model(config: Config) -> None:
    """Проверяет создание конвейера с необходимыми этапами."""
    model = build_model(config)

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == [
        "impute",
        "encode",
        "scale",
        "classifier",
    ]


def test_model_is_not_fitted(config: Config) -> None:
    """Проверяет, что созданная модель ещё не обучена."""
    model = build_model(config)

    with pytest.raises(NotFittedError):
        check_is_fitted(model)


def test_build_independent_models(config: Config) -> None:
    """Проверяет создание независимых экземпляров модели."""
    first_model = build_model(config)
    second_model = build_model(config)

    assert first_model is not second_model

    for step in first_model.named_steps:
        assert first_model.named_steps[step] is not second_model.named_steps[step]
