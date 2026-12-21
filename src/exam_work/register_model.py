import argparse
import os
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split

from .config import load_config
from .data import load_data
from .experiments import (
    EXPERIMENT_NAME,
    MODEL_NAME,
    calculate_metrics,
    create_model,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    config = load_config(Path("config.toml"))

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    source_run = mlflow.get_run(args.run_id)

    if source_run.info.status != "FINISHED":
        raise ValueError("Source experiment is not finished")

    best_c = float(source_run.data.params["C"])
    best_auc = source_run.data.metrics["val_roc_auc"]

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

    with mlflow.start_run(run_name="final_model"):
        model = create_model(config, best_c)
        model.fit(x_pool, y_pool)

        metrics = calculate_metrics(model, x_test, y_test)

        mlflow.log_params(
            {
                "C": best_c,
                "source_run_id": args.run_id,
                "random_state": config.random_state,
                "max_iter": config.max_iter,
                "n_neighbors": config.n_neighbors,
                "n_train": len(x_pool),
            }
        )

        mlflow.log_metric("selected_val_roc_auc", best_auc)

        mlflow.log_metrics(
            {f"test_{key}": value for key, value in metrics.items()}
        )

        signature = infer_signature(
            x_pool,
            model.predict(x_pool),
        )

        requirements = [
            f"{package}=={version(package)}"
            for package in (
                "mlflow",
                "scikit-learn",
                "category-encoders",
                "pandas",
                "numpy",
                "scipy",
                "cloudpickle",
            )
        ]

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=x_pool.head(5),
            serialization_format="cloudpickle",
            code_paths=["src/exam_work"],
            pip_requirements=requirements,
        )

        registered = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME,
        )

        model_uri = f"models:/{MODEL_NAME}/{registered.version}"

        loaded_model = mlflow.sklearn.load_model(model_uri)

        np.testing.assert_array_equal(
            model.predict(x_test),
            loaded_model.predict(x_test),
        )

        client = MlflowClient()

        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            registered.version,
        )

        output = Path("outputs/mlflow")
        output.mkdir(parents=True, exist_ok=True)

        model_path = mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri,
            dst_path=str(output.resolve()),
        )

        mlflow.log_artifact("config.toml")

        print("\nBest C:", best_c)
        print("Final test metrics:", metrics)
        print("Registered model:", model_uri)
        print("Model alias: champion")
        print("Packaged model:", model_path)
        print("Prediction parity: PASSED")


if __name__ == "__main__":
    main()