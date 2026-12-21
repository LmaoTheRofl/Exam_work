# Запуск Titanic API

Из корня проекта в WSL запустите MLflow, зарегистрируйте модель и только затем запускайте API. Оба контейнера используют один образ с версиями библиотек из `uv.lock`. Модель загружается при старте API. В образе нет датасета и весов.

## 1. Собрать образ и запустить MLflow

```bash
docker compose build mlflow
docker compose up -d --wait mlflow
export MLFLOW_TRACKING_URI=http://localhost:5000
```

Откройте [MLflow](http://localhost:5000). Если порт занят другим MLflow, сначала определите, в каком реестре хранится модель. У нового Compose собственный пустой том `registry` для SQLite и артефактов. Он сохраняется после `docker compose down`.

## 2. Зарегистрировать модель в MLflow 3.18.1

Если в этом реестре уже есть нужная версия `titanic-classifier` с алиасом `champion`, переходите к шагу 3. Для пустого реестра выполните команды ниже из корня проекта в том же терминале. Второй сервер из [инструкции по MLflow](docs/mlflow.md) запускать не нужно.

Подготовьте `train.csv`, `test.csv` и `gender_submission.csv` в каталоге из `config.toml`. Если у вас архив Titanic в корне проекта, распакуйте его командой `mkdir -p kaggle/input/titanic && unzip -n titanic.zip -d kaggle/input/titanic`.

```bash
uv sync --locked
uv run --locked python -m exam_work.experiments
```

В MLflow откройте эксперимент `titanic-survival`. Среди трёх новых запусков выберите максимальный `val_roc_auc`. Скопируйте Run ID выбранного запуска и подставьте его вместо `RUN_ID` в команду ниже.

```bash
uv run --locked python -m exam_work.register_model --run-id RUN_ID
```

Скрипт регистрирует новую версию, проверяет совпадение прогнозов и переводит на неё алиас `champion`. В общем реестре согласуйте смену алиаса с командой. Модель содержит `FunctionTransformer(prepare_features)` и принимает девять исходных полей. Загружайте только доверенные пакеты, поскольку при десериализации cloudpickle может выполняться код.

## 3. Запустить API

```bash
docker compose up -d --wait api
curl -fsS http://localhost:8000/health
```

Внутри Compose адрес MLflow — `http://mlflow:5000`. Если загрузка `models:/titanic-classifier@champion` не удалась, API завершится при старте. Посмотрите `docker compose logs --tail 50 api`. После смены алиаса выполните `docker compose restart api` и дождитесь успешного ответа на `/health`.

Если MLflow уже запущен на хосте и нужная модель есть там, можно запустить API прямо в WSL без Compose.

```bash
uv sync --locked
MLFLOW_TRACKING_URI=http://localhost:5000 uv run --locked uvicorn exam_work.api:app --port 8000
```

## 4. Получить прогноз

Откройте [Swagger UI](http://localhost:8000/docs) или выполните в другом терминале

```bash
curl -fsS http://localhost:8000/predict --json '{
  "Pclass": 3, "Sex": "male", "Age": 22, "SibSp": 1, "Parch": 0,
  "Ticket": "A/5 21171", "Fare": 7.25, "Cabin": null, "Embarked": "S"
}'
```

Ответ содержит `Survived` со значением 0 или 1. Поля Age, Fare, Cabin и Embarked можно пропустить или передать как null. Неверный формат запроса возвращает HTTP 422. Для тестов без сервера используйте `uv run --locked pytest tests/test_api.py`.

## Публикация

После слияния в main и успешного CI выберите в GitHub Actions **Publish Titanic image → Run workflow → main**. Задача собирает образ, проверяет импорт API и публикует его в GitHub Container Registry с тегом SHA коммита. Репозиторию нужно разрешение на запись пакетов. Адрес образа в нижнем регистре — `ghcr.io/lmaotherofl/exam_work:<SHA>`. Публикация запускается вручную.
