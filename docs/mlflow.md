# Experiment Tracking & Model Registry

## Цель

Отслеживание экспериментов, сравнение конфигураций
логистической регрессии, регистрация и упаковка
лучшей модели с помощью MLflow.

## Запуск MLflow

```bash
mkdir -p ~/projects/exam-mlflow-state

uv run --locked mlflow server \
    --backend-store-uri "sqlite:///$HOME/projects/exam-mlflow-state/mlflow.db" \
    --artifacts-destination "$HOME/projects/exam-mlflow-state/artifacts" \
    --host 127.0.0.1 \
    --port 5000
```

Адрес сервера задаётся через MLFLOW_TRACKING_URI.
Значение по умолчанию: http://127.0.0.1:5000.

## Эксперименты

```bash
uv run --locked python -m exam_work.experiments
```

Разбиение датасета:

- Train: 569 записей.
- Validation: 143 записи.
- Test: 179 записей.

| Configuration | C | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Strong regularization | 0.1 | 0.7552 | 0.6237 | 0.8246 |
| Baseline | 1.0 | 0.7622 | 0.6458 | 0.7599 |
| Weak regularization | 10.0 | 0.7552 | 0.6316 | 0.7103 |

Критерий выбора лучшей модели — validation ROC-AUC.

## Регистрация модели

```bash
uv run --locked python -m exam_work.register_model \
    --run-id RUN_ID
```

RUN_ID — идентификатор лучшего запуска из MLflow.

Выбранная модель переобучается на объединённых
train и validation выборках и оценивается на test.

## Финальные результаты

| Metric | Value |
|---|---:|
| Test Accuracy | 0.7933 |
| Test F1 | 0.7040 |
| Test ROC-AUC | 0.8419 |

Имя зарегистрированной модели: titanic-classifier.

Алиас лучшей модели: champion.

## Model Packaging

MLflow-пакет содержит:

- обученную логистическую регрессию;
- встроенный препроцессинг;
- сигнатуру модели;
- пример входных данных;
- зависимости;
- исходный код необходимых модулей.

## Загрузка модели

```python
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://127.0.0.1:5000")

model = mlflow.sklearn.load_model(
    "models:/titanic-classifier@champion"
)
```

Для разработки без Tracking Server:

```python
model = mlflow.sklearn.load_model("outputs/mlflow")
```

Входные поля:

Pclass, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked.

Предобработка выполняется внутри модели.
Отдельный вызов prepare_features не требуется.

Формат сериализации — cloudpickle.
Следует загружать только доверенные пакеты моделей.

## Проверки

- Сравнение предсказаний до и после регистрации: PASSED.
- Сравнение Registry и локального пакета: PASSED.
- Предсказание при отсутствующем Cabin: PASSED.