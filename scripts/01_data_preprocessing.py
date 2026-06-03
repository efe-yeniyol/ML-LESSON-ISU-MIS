from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wine_quality_ml.data_preprocessing import (
    add_binary_target,
    detect_outliers_iqr,
    load_dataset,
    print_dataset_summary,
    split_features_target,
)


def main():
    df = add_binary_target(load_dataset())
    print_dataset_summary(df)

    print("\nOutlier counts by column:")
    print(detect_outliers_iqr(df))

    X_train, X_test, y_train, y_test = split_features_target(df)
    print("\nTrain/test split:")
    print("X_train:", X_train.shape, "X_test:", X_test.shape)
    print("y_train:", y_train.shape, "y_test:", y_test.shape)


if __name__ == "__main__":
    main()
