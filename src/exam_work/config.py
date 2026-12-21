import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    data_dir: Path
    submission_path: Path
    test_size: float
    random_state: int
    categorical_columns: list[str]
    categorical_strategy: str
    n_neighbors: int
    max_iter: int
    cmap: str


def load_config(path: Path) -> Config:
    path = path.resolve()
    with path.open("rb") as file:
        settings = tomllib.load(file)

    return Config(
        data_dir=path.parent / settings["paths"]["data_dir"],
        submission_path=path.parent / settings["paths"]["submission_path"],
        **settings["split"],
        **settings["preprocessing"],
        **settings["model"],
        **settings["plot"],
    )
