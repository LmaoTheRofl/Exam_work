from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from exam_work.__main__ import main


def test_main_creates_submission(
    passengers: pd.DataFrame,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Проверяет запуск проекта без реальных данных Kaggle."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    train = passengers.copy()
    test = passengers.drop(columns=["Survived"]).copy()
    template = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": 0})

    train.to_csv(data_dir / "train.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)
    template.to_csv(data_dir / "gender_submission.csv", index=False)

    (tmp_path / "config.toml").write_text(
        """
[paths]
data_dir = "data"
submission_path = "outputs/submission.csv"

[split]
test_size = 0.25
random_state = 15

[preprocessing]
categorical_columns = ["Ticket", "Cabin", "Embarked"]
categorical_strategy = "most_frequent"
n_neighbors = 5

[model]
max_iter = 100

[plot]
cmap = "viridis"
""".strip(),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)

    main()

    output = tmp_path / "outputs" / "submission.csv"
    assert output.exists()

    result = pd.read_csv(output)
    assert len(result) == len(test)
    assert result.columns.tolist() == ["PassengerId", "Survived"]
    assert result["PassengerId"].tolist() == test["PassengerId"].tolist()
    assert set(result["Survived"]).issubset({0, 1})
