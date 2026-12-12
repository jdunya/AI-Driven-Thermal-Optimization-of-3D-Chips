"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-12
Description:
This module is responsible for fitting the temperature surrogate models. It trains
the ridge baseline and Gaussian process regressors, calibrates the safety buffer
multiplier, and computes regression metrics and thermal pass/fail decision counts.
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def predict_gp(models, inputs):
    means, deviations = zip(*(model.predict(inputs, return_std=True) for model in models), strict=True)
    return np.column_stack(means), np.column_stack(deviations)


def fit_surrogates(train_x, train_y, validation_x, validation_y):
    scores = {}
    baseline_candidates = []
    for degree in (1, 2, 3):
        name = f"ridge_degree_{degree}"
        model = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False),
                              StandardScaler(), Ridge(alpha=0.01))
        model.fit(train_x, train_y)
        scores[name] = float(np.abs(model.predict(validation_x) - validation_y).mean())
        baseline_candidates.append((name, model))

    gp_candidates = []
    for nu in (1.5, 2.5):
        name = f"matern_{nu}"
        models = []
        for target in train_y.T:
            kernel = ConstantKernel(1.0, (1e-2, 1e4)) * Matern(
                np.ones(train_x.shape[1]), length_scale_bounds=(0.1, 100.0), nu=nu,
            )
            model = make_pipeline(StandardScaler(), GaussianProcessRegressor(
                kernel=kernel, normalize_y=True, alpha=1e-8, random_state=2026,
            ))
            models.append(model.fit(train_x, target))
        mean, _ = predict_gp(models, validation_x)
        scores[name] = float(np.abs(mean - validation_y).mean())
        gp_candidates.append((name, models))

    baseline_name, baseline = min(baseline_candidates, key=lambda pair: scores[pair[0]])
    gp_name, gps = min(gp_candidates, key=lambda pair: scores[pair[0]])
    return baseline, gps, {"baseline": baseline_name, "gp": gp_name, "validation_mae_c": scores}


def upper_multiplier(actual, mean, deviation, level=0.95):
    # Calibrate a shared one-sided multiplier using the worse error per row.
    scores = np.max((actual - mean) / np.maximum(deviation, 1e-9), axis=1)
    rank = int(np.ceil((len(scores) + 1) * level))
    if not 1 <= rank <= len(scores):
        raise ValueError("Not enough validation rows for the requested coverage level")
    return max(0.0, float(np.sort(scores)[rank - 1]))


def thermal_decisions(actual, estimate, limits):
    safe = np.all(actual <= limits, axis=1)
    predicted_safe = np.all(estimate <= limits, axis=1)
    false_safe = int(np.count_nonzero(~safe & predicted_safe))
    count = int(predicted_safe.sum())
    return {
        "reference_safe": int(safe.sum()), "predicted_safe": count,
        "false_safe": false_safe, "false_safe_fraction_of_predicted_safe": false_safe / count if count else None,
        "false_reject": int(np.count_nonzero(safe & ~predicted_safe)),
    }


def regression_metrics(actual, predicted):
    error = predicted - actual
    return {
        "mae_c": np.abs(error).mean(axis=0).tolist(),
        "rmse_c": np.sqrt(np.square(error).mean(axis=0)).tolist(),
        "max_abs_error_c": np.abs(error).max(axis=0).tolist(),
    }
