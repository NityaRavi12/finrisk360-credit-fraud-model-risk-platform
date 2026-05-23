import numpy as np

from src.monitoring.psi import calculate_psi, interpret_psi


def test_calculate_psi_returns_float():
    expected = np.random.normal(0, 1, 100)
    actual = np.random.normal(0.1, 1, 100)

    psi = calculate_psi(expected, actual)

    assert isinstance(psi, float)
    assert psi >= 0


def test_interpret_psi():
    assert interpret_psi(0.05) == "No significant drift"
    assert interpret_psi(0.15) == "Moderate drift"
    assert interpret_psi(0.30) == "Significant drift - model review required"
