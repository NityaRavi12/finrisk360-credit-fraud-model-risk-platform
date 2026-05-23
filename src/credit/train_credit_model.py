import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from src.common.config import CREDIT_MODEL_DIR, MLFLOW_EXPERIMENT_CREDIT
from src.common.metrics import classification_metrics
from src.common.mlflow_utils import setup_mlflow, log_metrics, log_params


def train_credit_model():
    CREDIT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X, y = make_classification(
        n_samples=6000,
        n_features=18,
        n_informative=10,
        n_redundant=4,
        weights=[0.85, 0.15],
        random_state=24,
    )

    feature_names = [f"credit_feature_{i}" for i in range(X.shape[1])]
    X = pd.DataFrame(X, columns=feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=24
    )

    model = GradientBoostingClassifier(random_state=24)

    setup_mlflow(MLFLOW_EXPERIMENT_CREDIT)

    with mlflow.start_run(run_name="credit_gradient_boosting_baseline"):
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = classification_metrics(y_test, y_pred, y_prob)
        params = {
            "model_type": "GradientBoostingClassifier",
            "use_case": "credit_underwriting",
            "target": "default_probability",
        }

        log_params(params)
        log_metrics(metrics)

        model_path = CREDIT_MODEL_DIR / "credit_model.joblib"
        joblib.dump(model, model_path)

        mlflow.sklearn.log_model(model, "credit_model")

    print("Credit model trained and saved.")
    print(metrics)


if __name__ == "__main__":
    train_credit_model()
