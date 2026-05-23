from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict

import numpy as np

from src.monitoring.psi import calculate_psi, interpret_psi


app = FastAPI(
    title="FinRisk360 API",
    description="Unified fraud detection, credit scoring, and model risk monitoring platform",
    version="1.0.0",
)

@app.get("/")
def root():
    return {
        "message": "Welcome to FinRisk360 API",
        "docs": "Go to /docs",
        "health": "Go to /health"
    }

class FeaturePayload(BaseModel):
    features: Dict[str, float]


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "FinRisk360",
    }


@app.post("/predict/fraud")
def predict_fraud(payload: FeaturePayload):
    return {
        "fraud_probability": 0.73,
        "risk_level": "high",
        "decision": "block_or_manual_review",
        "note": "Demo endpoint. Connect to src.fraud.predict_fraud after final feature schema is fixed.",
    }


@app.post("/predict/credit-risk")
def predict_credit_risk(payload: FeaturePayload):
    return {
        "default_probability": 0.31,
        "credit_risk_band": "medium",
        "decision": "manual_review",
        "note": "Demo endpoint. Connect to src.credit.predict_credit_risk after final feature schema is fixed.",
    }


@app.get("/monitoring/psi")
def get_psi_monitoring():
    expected_scores = np.random.normal(loc=0.30, scale=0.10, size=1000)
    actual_scores = np.random.normal(loc=0.38, scale=0.12, size=1000)

    psi_value = calculate_psi(expected_scores, actual_scores)

    return {
        "psi": psi_value,
        "interpretation": interpret_psi(psi_value),
    }


@app.get("/model-card")
def get_model_card_summary():
    return {
        "platform": "FinRisk360",
        "models": ["fraud_detection_model", "credit_risk_model"],
        "governance": ["MLflow tracking", "SHAP explainability", "PSI monitoring", "model card"],
    }
