import joblib
import pandas as pd

from src.common.config import CREDIT_MODEL_DIR


def load_credit_model():
    model_path = CREDIT_MODEL_DIR / "credit_model.joblib"
    return joblib.load(model_path)


def underwriting_decision(default_probability: float):
    if default_probability < 0.20:
        return "approve", "low"
    if default_probability < 0.45:
        return "manual_review", "medium"
    return "decline", "high"


def predict_credit_risk(features: dict):
    model = load_credit_model()
    X = pd.DataFrame([features])

    default_probability = float(model.predict_proba(X)[0, 1])
    decision, risk_band = underwriting_decision(default_probability)

    return {
        "default_probability": default_probability,
        "credit_risk_band": risk_band,
        "decision": decision,
    }
