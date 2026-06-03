from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def get_probabilities(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def evaluate_model(name, model, X_test, y_test, verbose=True):
    y_pred = model.predict(X_test)
    y_prob = get_probabilities(model, X_test)

    metrics = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
    }

    if verbose:
        print(f"\n===== {name} =====")
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        for key in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
            print(f"{key:9}: {metrics[key]}")
        print(classification_report(y_test, y_pred))

    return metrics
