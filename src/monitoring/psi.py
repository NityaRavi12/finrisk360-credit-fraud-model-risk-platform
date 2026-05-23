import numpy as np


def calculate_psi(expected, actual, buckets=10):
    expected = np.array(expected)
    actual = np.array(actual)

    expected_counts, bin_edges = np.histogram(expected, bins=buckets)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    expected_percents = expected_counts / len(expected)
    actual_percents = actual_counts / len(actual)

    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)

    psi = np.sum(
        (actual_percents - expected_percents)
        * np.log(actual_percents / expected_percents)
    )

    return float(psi)


def interpret_psi(psi_value):
    if psi_value < 0.10:
        return "No significant drift"
    if psi_value < 0.25:
        return "Moderate drift"
    return "Significant drift - model review required"
