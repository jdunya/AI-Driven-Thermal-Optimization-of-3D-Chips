"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-12
Description:
This module is responsible for the constrained Bayesian search over the finite
thermal design grid. It builds the candidate grid, scores candidates with the
acquisition function, and runs the random, power-only, and Bayesian strategies
under a matched finite-element budget.
"""

from itertools import product

import numpy as np
from scipy.special import ndtr
from sklearn.base import clone
from sklearn.pipeline import make_pipeline

from .surrogate import predict_gp

METHODS = ("random", "power_only", "bayesian")


def design_grid():
    # Columns match the Phase 3 surrogate; memory load is fixed at 20 W.
    return np.array(list(product(range(15, 71), [20], range(50, 151, 25),
                                 range(3, 9), range(10_000, 20_001, 2_500))), dtype=float)


def acquisition(power, mean, std, limits, incumbent):
    # Factorized probability of feasibility under the two independent GPs.
    probability = np.prod(ndtr((limits - mean) / np.maximum(std, 1e-9)), axis=1)
    if incumbent is None:
        return probability
    return np.maximum(power - incumbent, 0.0) * probability


def run_search(method, grid, order, initial_count, budget, limits, evaluate, posterior=None):
    # Measure every selected design with FEM, counting even failed designs.
    if method not in METHODS or not 0 < initial_count <= budget <= len(grid):
        raise ValueError("Invalid search method or evaluation budget")
    available = order.copy()
    indices, temperatures, incumbent_trace = [], [], []
    incumbent = None
    for step in range(budget):
        if step < initial_count or method == "random":
            choice = 0
        elif method == "power_only":
            choice = np.argmax(grid[available, 0])
        else:
            # Skip posterior work on points that cannot beat an observed feasible design.
            eligible = np.flatnonzero(grid[available, 0] > incumbent) if incumbent is not None else np.arange(len(available))
            if len(eligible):
                candidates = grid[available[eligible]]
                mean, std = posterior(grid[indices], np.array(temperatures), candidates)
                scores = acquisition(candidates[:, 0], mean, std, limits, incumbent)
                choice = eligible[np.argmax(scores)]
            else:
                choice = 0
        index = available[choice]
        available = np.delete(available, choice)
        actual = evaluate(grid[index])
        indices.append(index)
        temperatures.append(actual)
        power = grid[index, 0]
        if np.all(actual <= limits) and (incumbent is None or power > incumbent):
            incumbent = float(power)
        incumbent_trace.append(incumbent)
    return np.array(indices), np.array(temperatures), incumbent_trace


def make_posterior(gps, train_x, train_y):
    # Start with Phase 3 models and condition each trial on its own FEM data.
    def predict(new_x, new_y, candidates):
        inputs = np.vstack((train_x, new_x))
        targets = np.vstack((train_y, new_y))
        models = []
        for i, (scaler, regressor) in enumerate(gps):
            updated = clone(regressor).set_params(kernel=regressor.kernel_, optimizer=None)
            updated.fit(scaler.transform(inputs), targets[:, i])
            models.append(make_pipeline(scaler, updated))
        return predict_gp(models, candidates)

    return predict
