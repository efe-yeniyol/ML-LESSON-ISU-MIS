from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from wine_quality_ml.config import BINARY_TARGET_COLUMN, OUTPUT_DIR, TARGET_COLUMN
from wine_quality_ml.data_preprocessing import add_binary_target, load_dataset


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_binary_target(load_dataset())

    plt.figure(figsize=(6, 4))
    sns.countplot(x=BINARY_TARGET_COLUMN, data=df)
    plt.title("Class Distribution: 0=Low Quality, 1=High Quality")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    df.drop(columns=[TARGET_COLUMN]).hist(bins=20, figsize=(16, 10))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_histograms.png", dpi=150)
    plt.close()

    print(f"EDA plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
