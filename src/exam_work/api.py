"""HTTP-интерфейс упакованной модели Titanic."""

import os
from contextlib import asynccontextmanager
from typing import Literal

import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

MODEL_URI = "models:/titanic-classifier@champion"


class Passenger(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    Pclass: Literal[1, 2, 3]
    Sex: Literal["male", "female"]
    Age: float | None = Field(default=None, ge=0)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Ticket: str = Field(min_length=1)
    Fare: float | None = Field(default=None, ge=0)
    Cabin: str | None = None
    Embarked: Literal["C", "Q", "S"] | None = None


class Prediction(BaseModel):
    Survived: Literal[0, 1]


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    app.state.model = mlflow.sklearn.load_model(MODEL_URI)
    yield


app = FastAPI(title="Titanic API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/predict")
def predict(passenger: Passenger, request: Request) -> Prediction:
    # sklearn ожидает NaN для пропусков. Все преобразования выполняет модель.
    row = {k: np.nan if v is None else v for k, v in passenger.model_dump().items()}
    prediction = request.app.state.model.predict(pd.DataFrame([row]))
    return Prediction(Survived=int(prediction[0]))
