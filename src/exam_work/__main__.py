from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from .config import load_config
from .data import load_data, prepare_features, save_submission
from .model import evaluate_model, fit_model


def main() -> None:
    config = load_config(Path("config.toml"))
    df_train, df_test, df_sb = load_data(config.data_dir)
    x = prepare_features(df_train)
    y = df_train["Survived"]

    train_score, test_score, matrix, report = evaluate_model(x, y, config)
    print("Accuracy Score of Train Data is ", train_score)
    print("Accuracy Score of Test Data is ", test_score)
    print("Confusion Matrix of Test Data:")
    print(matrix)
    print("Classification Report of Test Data:")
    print(report)

    final_model = fit_model(x, y, config)
    final_y_pred = final_model.predict(prepare_features(df_test))
    save_submission(df_sb, final_y_pred, config.submission_path)

    sns.heatmap(matrix, annot=True, cmap=config.cmap)
    plt.xlabel("Predicted Scores")
    plt.ylabel("Actual Scores")
    plt.show()


if __name__ == "__main__":
    main()
