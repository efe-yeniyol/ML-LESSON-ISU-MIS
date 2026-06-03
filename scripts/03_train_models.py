from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib

from wine_quality_ml.config import OUTPUT_DIR
from wine_quality_ml.data_preprocessing import add_binary_target, load_dataset, split_features_target
from wine_quality_ml.evaluate import evaluate_model
from wine_quality_ml.models import build_models


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = add_binary_target(load_dataset())
    X_train, X_test, y_train, y_test = split_features_target(df)

    models = build_models()
    trained_models = {}
    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        results.append(evaluate_model(name, model, X_test, y_test))

    joblib.dump(trained_models, OUTPUT_DIR / "trained_models.joblib")
    print(f"\nTrained models saved to: {OUTPUT_DIR / 'trained_models.joblib'}")


if __name__ == "__main__":
    main()
