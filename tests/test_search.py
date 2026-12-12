"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-27
Description:
This module is responsible for testing the search code: the design grid bounds, the
acquisition function, and the shared initial samples, hot-run counting, and
posterior updates in the search loop.
"""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from thermal_twin.search import METHODS, acquisition, design_grid, run_search


def test_grid_matches_study_bounds():
    grid = design_grid()
    assert len(grid) == len(np.unique(grid, axis=0)) == 8400
    np.testing.assert_array_equal(grid.min(axis=0), [15, 20, 50, 3, 10_000])
    np.testing.assert_array_equal(grid.max(axis=0), [70, 20, 150, 8, 20_000])


def test_acquisition_accounts_for_both_limits_and_improvement():
    scores = acquisition(np.array([30, 40, 50]), np.array([[80, 80], [80, 90], [80, 80]]),
                         np.ones((3, 2)), np.array([95, 85]), 30)
    assert scores[0] == 0
    assert scores[2] > scores[1] > 0


def test_search_shares_initial_samples_counts_hot_runs_and_updates_posterior():
    grid = np.array([[10.], [20.], [30.], [40.]])
    order = np.array([0, 2, 1, 3])
    limits = np.array([95, 85])
    calls = []

    def evaluate(point):
        return np.array([76 + point[0] / 2, 70])

    def posterior(new_x, new_y, candidates):
        calls.append((new_x.copy(), new_y.copy()))
        return np.array([evaluate(point) for point in candidates]), np.ones((len(candidates), 2)) * 0.2

    for method in METHODS:
        indices, _, trace = run_search(method, grid, order, 1, 3, limits, evaluate, posterior)
        assert indices[0] == 0 and len(set(indices)) == 3
        assert trace[0] == 10
        if method == "power_only":
            assert indices[1] == 3 and trace[1] == 10
        elif method == "bayesian":
            assert len(calls) == 2
            np.testing.assert_array_equal(calls[0][0], [[10]])
            np.testing.assert_array_equal(calls[0][1], [[81, 70]])
            np.testing.assert_array_equal(calls[1][0], [[10], [30]])
