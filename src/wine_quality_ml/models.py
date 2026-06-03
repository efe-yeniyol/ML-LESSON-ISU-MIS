from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE


def scaled_pipeline(classifier):
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", classifier),
        ]
    )


def tree_pipeline(classifier):
    return Pipeline(
        steps=[
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", classifier),
        ]
    )


def build_models():
    linear_svc = CalibratedClassifierCV(
        LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_STATE)
    )

    try:
        from xgboost import XGBClassifier

        xgboost_model = XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            reg_alpha=0.1,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
        xgboost_name = "XGBoost"
    except Exception as exc:
        print(
            "Warning: XGBoost could not be imported. "
            "Using HistGradientBoostingClassifier fallback. "
            f"Original error: {exc}"
        )
        xgboost_model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            max_leaf_nodes=31,
            random_state=RANDOM_STATE,
        )
        xgboost_name = "XGBoost fallback (HistGradientBoosting)"

    return {
        "Logistic Regression": scaled_pipeline(
            LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
        ),
        "Linear SVC": scaled_pipeline(linear_svc),
        "SVM RBF": scaled_pipeline(
            SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=RANDOM_STATE)
        ),
        "Decision Tree": tree_pipeline(
            DecisionTreeClassifier(
                max_depth=5,
                min_samples_split=10,
                random_state=RANDOM_STATE,
            )
        ),
        "Random Forest": tree_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "Gradient Boosting": tree_pipeline(
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=4,
                random_state=RANDOM_STATE,
            )
        ),
        xgboost_name: tree_pipeline(xgboost_model),
        "KNN": scaled_pipeline(KNeighborsClassifier(n_neighbors=11, metric="euclidean")),
    }
