from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve

from wine_quality_ml.config import OUTPUT_DIR
from wine_quality_ml.data_preprocessing import add_binary_target, load_dataset, split_features_target
from wine_quality_ml.evaluate import evaluate_model, get_probabilities


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / "trained_models.joblib"

    if not model_path.exists():
        raise FileNotFoundError("Run scripts/03_train_models.py before model comparison.")

    df = add_binary_target(load_dataset())
    _, X_test, _, y_test = split_features_target(df)
    models = joblib.load(model_path)

    results = [evaluate_model(name, model, X_test, y_test, verbose=False) for name, model in models.items()]
    results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_results.csv", index=False)
    print(results_df.to_string(index=False))

    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.flatten()
    for i, (name, model) in enumerate(models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        sns.heatmap(cm, annot=True, fmt="d", ax=axes[i], cmap="Blues")
        axes[i].set_title(name)
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 7))
    for name, model in models.items():
        y_prob = get_probabilities(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = results_df.loc[results_df["Model"] == name, "ROC-AUC"].iloc[0]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curves - All Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=150)
    plt.close()

    champion = results_df.iloc[0]
    print(f"\nChampion model: {champion['Model']} | F1={champion['F1']} | ROC-AUC={champion['ROC-AUC']}")
    print(f"Comparison outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
