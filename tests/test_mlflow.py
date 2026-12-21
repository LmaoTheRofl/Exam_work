import shutil
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from exam_work import experiments, register_model
from exam_work.config import load_config


def test_mlflow_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    passengers: pd.DataFrame,
) -> None:
    root = Path(__file__).resolve().parents[1]

    shutil.copyfile(
        root / "config.toml",
        tmp_path / "config.toml",
    )

    shutil.copytree(
        root / "src" / "exam_work",
        tmp_path / "src" / "exam_work",
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    monkeypatch.chdir(tmp_path)

    config = load_config(Path("config.toml"))
    config.data_dir.mkdir(parents=True, exist_ok=True)

    # Синтетический датасет достаточного размера
    # для стратифицированного разбиения.
    train = pd.concat([passengers] * 8, ignore_index=True)
    train["PassengerId"] = range(1, len(train) + 1)

    test = passengers.drop(columns=["Survived"]).copy()
    test["PassengerId"] = range(1001, 1001 + len(test))

    template = pd.DataFrame(
        {
            "PassengerId": test["PassengerId"],
            "Survived": 0,
        }
    )

    train.to_csv(config.data_dir / "train.csv", index=False)
    test.to_csv(config.data_dir / "test.csv", index=False)
    template.to_csv(
        config.data_dir / "gender_submission.csv",
        index=False,
    )

    # Изолированная база MLflow без отдельного сервера.
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    previous_tracking_uri = mlflow.get_tracking_uri()
    previous_registry_uri = mlflow.get_registry_uri()

    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    try:
        # Experiment Tracking.
        experiments.main()

        client = MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

        experiment = client.get_experiment_by_name(experiments.EXPERIMENT_NAME)

        assert experiment is not None

        runs = client.search_runs([experiment.experiment_id])

        assert len(runs) == 3

        for run in runs:
            assert run.info.status == "FINISHED"
            assert "C" in run.data.params
            assert "val_accuracy" in run.data.metrics
            assert "val_f1" in run.data.metrics
            assert "val_roc_auc" in run.data.metrics

        best = max(
            runs,
            key=lambda run: run.data.metrics["val_roc_auc"],
        )

        # Model Registry и Model Packaging.
        monkeypatch.setattr(
            sys,
            "argv",
            ["register_model", "--run-id", best.info.run_id],
        )

        register_model.main()

        champion = client.get_model_version_by_alias(
            experiments.MODEL_NAME,
            "champion",
        )

        assert int(champion.version) == 1

        # Загрузка зарегистрированной модели.
        registered = mlflow.sklearn.load_model(
            f"models:/{experiments.MODEL_NAME}@champion"
        )

        # Загрузка локального пакета.
        packages = list(Path("outputs/mlflow").rglob("MLmodel"))

        assert len(packages) == 1

        local = mlflow.sklearn.load_model(str(packages[0].parent))

        x = passengers.drop(columns=["PassengerId", "Name", "Survived"])

        predictions = registered.predict(x)

        assert len(predictions) == len(passengers)

        np.testing.assert_array_equal(
            predictions,
            local.predict(x),
        )

    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)
        mlflow.set_registry_uri(previous_registry_uri)
