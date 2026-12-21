from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from exam_work import api

PASSENGER = {
    "Pclass": 3,
    "Sex": "male",
    "Age": 22,
    "SibSp": 1,
    "Parch": 0,
    "Ticket": "A/5 21171",
    "Fare": 7.25,
    "Cabin": None,
    "Embarked": "S",
}


@pytest.fixture
def service(monkeypatch):
    model = Mock()
    model.predict.return_value = [1]
    load = Mock(return_value=model)
    monkeypatch.setattr(api.mlflow.sklearn, "load_model", load)
    monkeypatch.setattr(api.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    with TestClient(api.app) as client:
        yield client, model
    load.assert_called_once_with("models:/titanic-classifier@champion")
    api.mlflow.set_tracking_uri.assert_called_once_with("http://mlflow:5000")


def test_predict_raw_features(service):
    client, model = service
    assert client.get("/health").json()["status"] == "ok"
    response = client.post("/predict", json=PASSENGER)
    assert response.json() == {"Survived": 1}
    frame = model.predict.call_args.args[0]
    assert list(frame.columns) == list(PASSENGER)
    assert frame.loc[0, "Sex"] == "male"
    assert pd.isna(frame.loc[0, "Cabin"])


@pytest.mark.parametrize(
    "change", [{"Age": -1}, {"Sex": 1}, {"Pclass": 4}, {"Survived": 0}]
)
def test_invalid_passenger(service, change):
    client, model = service
    assert client.post("/predict", json=PASSENGER | change).status_code == 422
    model.predict.assert_not_called()


def test_missing_model_blocks_startup(monkeypatch):
    monkeypatch.setattr(api.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(
        api.mlflow.sklearn, "load_model", Mock(side_effect=RuntimeError)
    )
    with pytest.raises(RuntimeError), TestClient(api.app):
        pass
