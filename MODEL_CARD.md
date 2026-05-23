# FinRisk360 Model Card

## Project Name
FinRisk360: Credit Scoring, Fraud Detection & Model Risk Platform

## Intended Use
This project demonstrates a unified fintech risk platform for:
- Fraud detection
- Credit default risk scoring
- Underwriting decision support
- Model explainability
- Experiment tracking
- Model drift monitoring

## Models
1. Fraud Detection Model
2. Credit Risk Model

## Target Users
- Risk analysts
- Data scientists
- ML engineers
- Model governance teams
- Fintech product teams

## Inputs
The demo version uses synthetic structured financial-risk features.
A production version would use transaction, borrower, behavioral, and account-level features.

## Outputs
- Fraud probability
- Default probability
- Risk band
- Decision recommendation
- PSI drift status

## Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PSI drift score

## Explainability
SHAP can be added to explain model predictions and identify feature-level drivers.

## Monitoring
PSI is used to detect distribution shift between baseline and current model scores.

## Limitations
This project is for portfolio demonstration. It is not approved for real lending,
fraud blocking, or regulated decision-making.

## Governance Controls
- MLflow experiment tracking
- Model card documentation
- PSI drift monitoring
- Validation report
- Threshold review
- Human review band for uncertain predictions
