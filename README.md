# Titanic

Прогноз выживаемости пассажиров с помощью логистической регрессии.
Код [ноутбука](notebooks/titanic-prediction-using-logistic-regression.ipynb) из [Kaggle Titanic](https://www.kaggle.com/competitions/titanic/code?competitionId=3136&excludeNonAccessedDatasources=true) перенесён в Python-модули.

## Запуск с [uv](https://docs.astral.sh/uv/) и Python 3.12

Поместите [данные соревнования](https://www.kaggle.com/competitions/titanic/data) (`train.csv`, `test.csv`, `gender_submission.csv`) в `kaggle/input/titanic/`.
Запустите модель из корня проекта.

```bash
uv sync --locked
uv run --locked python -m exam_work
```

Параметры задаются в [config.toml](config.toml). Прогноз сохраняется в `outputs/submission.csv`.
