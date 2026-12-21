import os
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .config import Config, load_config
from .data import load_data, prepare_features
from .model import build_model

EXPERIMENT_NAME = "titanic-survival"
MODEL_NAME = "titanic-classifier"

CONFIGURATIONS = {
    "strong_regularization": 0.1,
    "baseline": 1.0,
    "weak_regularization": 10.0,
}


def create_model(config: Config, c: float) -> Pipeline:
    model = Pipeline(
        [
            (
                "features",
                FunctionTransformer(prepare_features, validate=False),
            ),
            ("model", build_model(config)),
        ]
    )

    model.set_params(model__classifier__C=c)

    return model


def calculate_metrics(
    model: Pipeline,
    x: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    predictions = model.predict(x)
    probabilities = model.predict_proba(x)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "f1": float(f1_score(y, predictions)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
    }


def main() -> None:
    config = load_config(Path("config.toml"))

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    train, _, _ = load_data(config.data_dir)

    x = train.drop(columns=["Survived", "PassengerId", "Name"])
    y = train["Survived"]

    x_pool, x_test, y_pool, y_test = train_test_split(
        x,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x_pool,
        y_pool,
        test_size=0.2,
        random_state=config.random_state,
        stratify=y_pool,
    )

    best_name = ""
    best_c = 1.0
    best_auc = -1.0

    print(f"Train: {len(x_train)}")
    print(f"Validation: {len(x_val)}")
    print(f"Test: {len(x_test)}")

    for name, c in CONFIGURATIONS.items():
        with mlflow.start_run(run_name=name):
            model = create_model(config, c)
            model.fit(x_train, y_train)

            metrics = calculate_metrics(model, x_val, y_val)

            mlflow.log_params(
                {
                    "C": c,
                    "max_iter": config.max_iter,
                    "n_neighbors": config.n_neighbors,
                    "random_state": config.random_state,
                    "n_train": len(x_train),
                    "n_validation": len(x_val),
                }
            )

            mlflow.log_metrics(
                {f"val_{key}": value for key, value in metrics.items()}
            )

            mlflow.log_artifact("config.toml")

            print(name, metrics)

            if metrics["roc_auc"] > best_auc:
                best_name = name
                best_c = c
                best_auc = metrics["roc_auc"]

    print("\nBest configuration:", best_name)
    print("Best C:", best_c)
    print("Best validation ROC-AUC:", best_auc)


if __name__ == "__main__":
    main()