"""Подготовка признаков и обучение логистической регрессии для Titanic."""

import pandas as pd
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def prepare_features(passengers: pd.DataFrame) -> pd.DataFrame:
    """Сформировать одинаковые признаки для train.csv и test.csv."""
    features = passengers.drop(
        columns=["PassengerId", "Name", "Survived"], errors="ignore"
    )
    features["Sex"] = features["Sex"].map({"male": 1, "female": 0})
    return features


def build_model() -> Pipeline:
    """Создать новый конвейер для обучения на выбранной выборке."""
    categorical = ["Ticket", "Cabin", "Embarked"]
    imputer = ColumnTransformer(
        [("categorical", SimpleImputer(strategy="most_frequent"), categorical)],
        remainder=KNNImputer(n_neighbors=5),
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    return Pipeline(
        [
            ("impute", imputer),
            ("encode", TargetEncoder(cols=categorical)),
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=100)),
        ]
    )
