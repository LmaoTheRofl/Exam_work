from pathlib import Path

import pytest

from exam_work.config import load_config


def test_load_config(tmp_path: Path) -> None:
    """Проверяет чтение параметров из TOML."""
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """
[paths]
data_dir = "data"
submission_path = "results/submission.csv"

[split]
test_size = 0.25
random_state = 42

[preprocessing]
categorical_columns = ["Ticket", "Cabin", "Embarked"]
categorical_strategy = "most_frequent"
n_neighbors = 3

[model]
max_iter = 250

[plot]
cmap = "viridis"
""".strip(),
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.data_dir == tmp_path / "data"
    assert config.submission_path == tmp_path / "results" / "submission.csv"
    assert config.test_size == 0.25
    assert config.random_state == 42
    assert config.categorical_columns == ["Ticket", "Cabin", "Embarked"]
    assert config.n_neighbors == 3
    assert config.max_iter == 250


def test_load_config_missing_file(tmp_path: Path) -> None:
    """Проверяет ошибку при отсутствии конфигурации."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")


def test_load_config_missing_section(tmp_path: Path) -> None:
    """Проверяет ошибку при отсутствии обязательных параметров."""
    config_file = tmp_path / "config.toml"
    config_file.write_text("[paths]\ndata_dir = 'data'\n", encoding="utf-8")

    with pytest.raises(KeyError):
        load_config(config_file)
