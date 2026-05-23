@'
# FinRisk360: Credit Scoring, Fraud Detection & Model Risk Platform

FinRisk360 is a unified fintech risk platform for credit scoring, fraud detection, MLflow experiment tracking, FastAPI deployment, Streamlit monitoring, and PSI-based model risk monitoring.

## Business Problem

Fintech and digital payments platforms need reliable systems to detect fraud, assess credit risk, monitor model drift, and support explainable model governance.

## Solution

FinRisk360 combines:

- Fraud detection for transaction risk scoring
- Credit scoring for underwriting decisions
- MLflow experiment tracking for model governance
- FastAPI endpoints for model-serving workflows
- Streamlit dashboard for monitoring
- PSI-based drift monitoring
- Model card documentation for responsible AI awareness

## Tech Stack

Python, scikit-learn, XGBoost, SHAP, MLflow, FastAPI, Streamlit, Docker, pytest.

## Project Structure

```text
src/
  fraud/
  credit/
  monitoring/
  governance/
  common/

api/
dashboard/
reports/
tests/
