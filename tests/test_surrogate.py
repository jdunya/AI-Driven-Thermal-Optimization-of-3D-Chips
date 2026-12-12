"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-23 
Description:
This module is responsible for testing the surrogate utilities: the safety buffer
multiplier and the thermal decision counts for both limits.
"""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from thermal_twin.surrogate import regression_metrics, thermal_decisions, upper_multiplier


def test_upper_multiplier_uses_worse_underprediction_across_both_tiers():
    actual = np.array([[1., 4.], [3., 2.], [2., 8.]])
    assert upper_multiplier(actual, np.ones_like(actual), np.full_like(actual, 2), level=0.5) == 1.5
    with pytest.raises(ValueError, match="Not enough"):
        upper_multiplier(actual, actual, np.ones_like(actual))


def test_decisions_count_both_kinds_of_error_and_require_both_limits():
    actual = np.array([[95., 85.], [96., 80.], [90., 86.]])
    estimate = np.array([[96., 85.], [94., 80.], [90., 86.]])
    limits = np.array([95., 85.])
    assert thermal_decisions(actual, estimate, limits) == {
        "reference_safe": 1, "predicted_safe": 1, "false_safe": 1,
        "false_safe_fraction_of_predicted_safe": 1.0, "false_reject": 1,
    }
    assert thermal_decisions(actual, estimate + 10, limits)["false_safe_fraction_of_predicted_safe"] is None
    assert regression_metrics(actual, estimate)["max_abs_error_c"] == [2., 0.]
