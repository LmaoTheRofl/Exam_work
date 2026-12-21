from pathlib import Path

import pandas as pd
import pytest

from exam_work.data import load_data, save_submission


def test_load_data(
    passengers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет загрузку трёх файлов Titanic."""
    train = passengers.copy()
    test = passengers.drop(columns=["Survived"])
    template = test[["PassengerId"]].copy()
    template["Survived"] = 0

    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    template.to_csv(tmp_path / "gender_submission.csv", index=False)

    loaded_train, loaded_test, loaded_template = load_data(tmp_path)

    pd.testing.assert_frame_equal(loaded_train, pd.read_csv(tmp_path / "train.csv"))
    pd.testing.assert_frame_equal(loaded_test, pd.read_csv(tmp_path / "test.csv"))
    pd.testing.assert_frame_equal(
        loaded_template, pd.read_csv(tmp_path / "gender_submission.csv")
    )


def test_load_data_rejects_mismatched_ids(
    passengers: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Проверяет ошибку при несовпадении PassengerId."""
    train = passengers.copy()
    test = passengers.drop(columns=["Survived"])
    template = test[["PassengerId"]].copy()
    template.loc[0, "PassengerId"] = 999

    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    template.to_csv(tmp_path / "gender_submission.csv", index=False)

    with pytest.raises(ValueError, match="PassengerId mismatch"):
        load_data(tmp_path)


def test_save_submission(tmp_path: Path) -> None:
    """Проверяет создание CSV с предсказаниями."""
    template = pd.DataFrame({"PassengerId": [101, 102, 103], "Survived": [0, 0, 0]})
    predictions = [1, 0, 1]
    output = tmp_path / "nested" / "submission.csv"

    save_submission(template, predictions, output)

    result = pd.read_csv(output)

    assert output.exists()
    assert result.columns.tolist() == ["PassengerId", "Survived"]
    assert result["PassengerId"].tolist() == [101, 102, 103]
    assert result["Survived"].tolist() == predictions
