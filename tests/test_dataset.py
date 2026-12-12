"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-14 
Description:
This module is responsible for testing dataset generation: reproducible and distinct
splits, feature units and heat balance, and paired boundary cases around the limits.
"""

import numpy as np
import pytest

from thermal_twin.dataset import (
    LOWER, SPLIT_SIZES, UPPER, boundary_cases, config_from_features,
    evaluate, minimum_margin, space_filling_splits,
)


def test_design_is_reproducible_and_splits_are_distinct():
    splits = space_filling_splits(2026)
    repeated = space_filling_splits(2026)
    for split, count in SPLIT_SIZES.items():
        points = splits[split]
        np.testing.assert_array_equal(points, repeated[split])
        assert points.shape == (count, len(LOWER))
        strata = np.floor(count * (points - LOWER) / (UPPER - LOWER))
        np.testing.assert_array_equal(np.sort(strata, axis=0), np.broadcast_to(
            np.arange(count)[:, None], points.shape,
        ))
    assert len(np.unique(np.vstack(list(splits.values())), axis=0)) == sum(SPLIT_SIZES.values())


def test_feature_units_and_heat_balance():
    config = config_from_features(LOWER)
    assert config.tim_thickness == pytest.approx(50e-6)
    result = evaluate(config)
    assert result.heat_removed == pytest.approx(20.0)


def test_boundary_cases_pair_feasible_and_infeasible_designs():
    cases = list(boundary_cases())
    assert len(cases) == 16
    for (safe, safe_result), (hot, hot_result) in zip(cases[::2], cases[1::2], strict=True):
        np.testing.assert_array_equal(safe[1:], hot[1:])
        assert 0 < hot[0] - safe[0] <= 0.5
        assert 0 <= minimum_margin(safe_result) <= 1
        assert -1 <= minimum_margin(hot_result) < 0
