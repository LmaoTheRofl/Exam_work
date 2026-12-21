# Запуск Titanic API

Из корня проекта в WSL запустите MLflow, зарегистрируйте модель и только затем запускайте API. Оба контейнера используют один образ с версиями библиотек из `uv.lock`. Модель загружается при старте API. В образе нет датасета и весов.

## 1. Собрать образ и запустить MLflow

```bash
docker compose build mlflow
docker compose up -d --wait mlflow
export MLFLOW_TRACKING_URI=http://localhost:5000
```

Откройте [MLflow](http://localhost:5000). Если порт занят другим MLflow, сначала определите, в каком реестре хранится модель. У нового Compose собственный пустой том `registry` для SQLite и артефактов. Он сохраняется после `docker compose down`.

## 2. Проверить модель с участником №4

Для первого запуска участник №4 регистрирует в этом MLflow модель `titanic-classifier` и назначает выбранной версии алиас `champion`. При регистрации из WSL используйте переменную из шага 1 в том же терминале. Проверьте, что артефакты доступны через сервер. Путь к файлу на компьютере автора внутри контейнера недоступен.

Модель должна принимать исходный DataFrame из девяти полей и включать `FunctionTransformer(prepare_features)`. В проверке с MLflow 3.19.0 формат skops не смог сериализовать этот пайплайн. Сработал вызов `mlflow.sklearn.log_model(..., serialization_format="cloudpickle")`. Загружайте только доверенные модели команды, поскольку при десериализации может выполняться код.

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
