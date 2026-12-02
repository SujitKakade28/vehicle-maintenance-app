"""Training / loading logic, copied from the notebook (same models, same settings)."""
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "vehicle_maintanance.csv"
MODEL_PATH = BASE_DIR / "best_model.joblib"
TARGET = "Maintenance_Required"


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def _build_models(X: pd.DataFrame) -> dict:
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numerical = X.select_dtypes(include="number").columns.tolist()

    def make_pre():
        return ColumnTransformer([
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ])

    return {
        "Logistic Regression": Pipeline([
            ("preprocessor", make_pre()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", make_pre()),
            ("model", DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", make_pre()),
            ("model", RandomForestClassifier(n_estimators=300, max_depth=12,
                                             min_samples_leaf=5, random_state=42, n_jobs=-1)),
        ]),
    }


def train_all() -> dict:
    """Train the 3 notebook models, pick the best by 5-fold CV accuracy."""
    df = load_data()
    X = df.drop(columns=["Vehicle_ID", TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    models = _build_models(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows, cv_scores, matrices = [], {}, {}
    for name, model in models.items():
        cv_scores[name] = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1).mean()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        matrices[name] = confusion_matrix(y_test, pred)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1 Score": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, prob),
            "Mean CV Accuracy": cv_scores[name],
        })

    metrics = pd.DataFrame(rows).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    best_name = max(cv_scores, key=cv_scores.get)
    best_model = models[best_name]

    # Feature importance (Random Forest / Decision Tree) or coefficient size (Logistic Regression)
    names = best_model.named_steps["preprocessor"].get_feature_names_out()
    est = best_model.named_steps["model"]
    values = est.feature_importances_ if hasattr(est, "feature_importances_") else abs(est.coef_[0])
    importance = (pd.DataFrame({"Feature": names, "Importance": values})
                  .sort_values("Importance", ascending=False).reset_index(drop=True))

    return {
        "model": best_model,
        "best_name": best_name,
        "metrics": metrics,
        "confusion": matrices[best_name],
        "importance": importance,
        "sklearn_version": sklearn.__version__,
    }


def load_or_train() -> dict:
    """Load the saved model if it exists and matches this scikit-learn version; else train + save."""
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            if bundle.get("sklearn_version") == sklearn.__version__:
                return bundle
        except Exception:
            pass
    bundle = train_all()
    joblib.dump(bundle, MODEL_PATH)
    return bundle
