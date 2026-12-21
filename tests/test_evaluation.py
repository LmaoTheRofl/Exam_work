import numpy as np
import pandas as pd

from exam_work.config import Config
from exam_work.data import prepare_features
from exam_work.model import evaluate_model


def test_evaluate_model(
    passengers: pd.DataFrame,
    config: Config,
) -> None:
    """Проверяет метрики и формат результатов оценки."""
    x = prepare_features(passengers)
    y = passengers["Survived"]

    train_score, test_score, matrix, report = evaluate_model(x, y, config)

    assert 0 <= train_score <= 1
    assert 0 <= test_score <= 1
    assert np.isfinite([train_score, test_score]).all()
    assert matrix.shape == (2, 2)
    assert matrix.sum() == 2
    assert isinstance(report, str)
    assert "accuracy" in report
