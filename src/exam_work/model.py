import pandas as pd
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config


def build_model(config: Config) -> Pipeline:
    categorical = config.categorical_columns
    categorical_imputer = SimpleImputer(strategy=config.categorical_strategy)
    imputer = ColumnTransformer(
        [("categorical", categorical_imputer, categorical)],
        remainder=KNNImputer(n_neighbors=config.n_neighbors),
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    return Pipeline(
        [
            ("impute", imputer),
            ("encode", TargetEncoder(cols=categorical)),
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=config.max_iter)),
        ]
    )


def fit_model(x: pd.DataFrame, y: pd.Series, config: Config) -> Pipeline:
    return build_model(config).fit(x, y)


def evaluate_model(x: pd.DataFrame, y: pd.Series, config: Config):
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, stratify=y, test_size=config.test_size, random_state=config.random_state
    )
    model = fit_model(x_train, y_train, config)
    y_pred = model.predict(x_test)
    return (
        model.score(x_train, y_train),
        model.score(x_test, y_test),
        confusion_matrix(y_test, y_pred),
        classification_report(y_test, y_pred),
    )
