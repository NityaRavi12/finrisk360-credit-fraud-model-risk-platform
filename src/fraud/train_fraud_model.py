import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.common.config import FRAUD_MODEL_DIR, MLFLOW_EXPERIMENT_FRAUD
from src.common.metrics import classification_metrics
from src.common.mlflow_utils import setup_mlflow, log_metrics, log_params


def train_fraud_model():
    FRAUD_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X, y = make_classification(
        n_samples=5000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        weights=[0.97, 0.03],
        random_state=42,
    )

    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    X = pd.DataFrame(X, columns=feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
    )

    setup_mlflow(MLFLOW_EXPERIMENT_FRAUD)

    with mlflow.start_run(run_name="fraud_random_forest_baseline"):
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = classification_metrics(y_test, y_pred, y_prob)
        params = {
            "model_type": "RandomForestClassifier",
            "n_estimators": 200,
            "max_depth": 8,
            "class_weight": "balanced",
            "use_case": "fraud_detection",
        }

        log_params(params)
        log_metrics(metrics)

        model_path = FRAUD_MODEL_DIR / "fraud_model.joblib"
        joblib.dump(model, model_path)

        mlflow.sklearn.log_model(model, "fraud_model")

    print("Fraud model trained and saved.")
    print(metrics)


if __name__ == "__main__":
    train_fraud_model()
