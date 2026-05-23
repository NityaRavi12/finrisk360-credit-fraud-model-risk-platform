from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = ROOT_DIR / "models"
FRAUD_MODEL_DIR = MODEL_DIR / "fraud"
CREDIT_MODEL_DIR = MODEL_DIR / "credit"

ARTIFACT_DIR = ROOT_DIR / "artifacts"
REPORT_DIR = ROOT_DIR / "reports"

MLFLOW_EXPERIMENT_FRAUD = "finrisk360-fraud-detection"
MLFLOW_EXPERIMENT_CREDIT = "finrisk360-credit-risk"
