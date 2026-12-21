import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from exam_work.config import Config
from exam_work.data import prepare_features
from exam_work.model import fit_model


@pytest.fixture
def trained_model(
    passengers: pd.DataFrame,
    config: Config,
) -> Pipeline:
    """Обучает модель на синтетических данных."""
    x = prepare_features(passengers)
    y = passengers["Survived"]

    return fit_model(x, y, config)


def test_model_prediction(
    trained_model: Pipeline,
    passengers: pd.DataFrame,
) -> None:
    """Проверяет количество и допустимые значения предсказаний."""
    X = prepare_features(passengers)

    predictions = trained_model.predict(X)

    assert predictions.shape == (len(X),)
    assert set(predictions).issubset({0, 1})


def test_prediction_probabilities(
    trained_model: Pipeline,
    passengers: pd.DataFrame,
) -> None:
    """Проверяет корректность вероятностей классов."""
    X = prepare_features(passengers)

    probabilities = trained_model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_missing_values_after_preprocessing(
    trained_model: Pipeline,
    passengers: pd.DataFrame,
) -> None:
    """Проверяет отсутствие пропусков после предобработки."""
    X = prepare_features(passengers)

    transformed = trained_model[:-1].transform(X)

    assert np.isfinite(transformed).all()


def test_unknown_categories(
    trained_model: Pipeline,
    passengers: pd.DataFrame,
) -> None:
    """Проверяет предсказание для ранее неизвестных категорий."""
    new_passenger = passengers.iloc[[0]].copy()
    new_passenger["Ticket"] = "UNKNOWN"
    new_passenger["Cabin"] = "Z99"

    X = prepare_features(new_passenger)
    predictions = trained_model.predict(X)

    assert len(predictions) == 1
    assert predictions[0] in {0, 1}


def test_model_serialization(
    trained_model: Pipeline,
    passengers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет сохранение предсказаний после загрузки модели."""
    X = prepare_features(passengers)
    model_path = tmp_path / "model.pkl"

    predictions_before = trained_model.predict(X)

    with model_path.open("wb") as file:
        pickle.dump(trained_model, file)

    with model_path.open("rb") as file:
        loaded_model = pickle.load(file)

    predictions_after = loaded_model.predict(X)

    np.testing.assert_array_equal(
        predictions_before,
        predictions_after,
    )


def test_prediction_does_not_refit_model(
    trained_model: Pipeline,
    passengers: pd.DataFrame,
) -> None:
    """Проверяет, что предсказание не изменяет параметры обучения."""
    X = prepare_features(passengers)
    scaler = trained_model.named_steps["scale"]
    classifier = trained_model.named_steps["classifier"]

    mean_before = scaler.mean_.copy()
    coefficients_before = classifier.coef_.copy()

    trained_model.predict(X)

    np.testing.assert_array_equal(mean_before, scaler.mean_)
    np.testing.assert_array_equal(coefficients_before, classifier.coef_)
