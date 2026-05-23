import numpy as np

from src.monitoring.psi import calculate_psi, interpret_psi


def generate_sample_psi_report():
    expected_scores = np.random.normal(loc=0.30, scale=0.10, size=1000)
    actual_scores = np.random.normal(loc=0.38, scale=0.12, size=1000)

    psi_value = calculate_psi(expected_scores, actual_scores)
    interpretation = interpret_psi(psi_value)

    report = {
        "psi": psi_value,
        "interpretation": interpretation,
        "monitoring_use_case": "credit_and_fraud_model_score_drift",
    }

    print(report)
    return report


if __name__ == "__main__":
    generate_sample_psi_report()
