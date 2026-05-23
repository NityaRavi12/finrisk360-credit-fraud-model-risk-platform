import joblib
import pandas as pd

from src.common.config import FRAUD_MODEL_DIR


def load_fraud_model():
    model_path = FRAUD_MODEL_DIR / "fraud_model.joblib"
    return joblib.load(model_path)


def predict_fraud(features: dict):
    model = load_fraud_model()
    X = pd.DataFrame([features])

    probability = float(model.predict_proba(X)[0, 1])

    if probability >= 0.70:
        decision = "block_or_manual_review"
        risk_level = "high"
    elif probability >= 0.35:
        decision = "manual_review"
        risk_level = "medium"
    else:
        decision = "approve"
        risk_level = "low"

    return {
        "fraud_probability": probability,
        "risk_level": risk_level,
        "decision": decision,
    }
