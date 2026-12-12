"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-11
Description:
This module is responsible for the seeded design of experiments for the thermal stack.
It defines the input feature bounds and temperature limits, generates the train,
validation, and test splits, runs each design through the finite-element model,
and builds the paired near-limit boundary cases.
"""

from dataclasses import replace

import numpy as np
from scipy.stats import qmc

from .model import StackConfig, simulate

FEATURES = (
    ("logic_power", "w", 15.0, 70.0, 1.0),
    ("memory_power", "w", 5.0, 25.0, 1.0),
    ("tim_thickness", "um", 50.0, 150.0, 1e-6),
    ("tim_conductivity", "w_mk", 3.0, 8.0, 1.0),
    ("convection_coefficient", "w_m2k", 10_000.0, 25_000.0, 1.0),
)
FEATURE_COLUMNS = tuple(f"{name}_{unit}" for name, unit, *_ in FEATURES)
LOWER = np.array([feature[2] for feature in FEATURES])
UPPER = np.array([feature[3] for feature in FEATURES])
SPLIT_SIZES = {"train": 256, "validation": 64, "test": 64}
LOGIC_LIMIT_C = 95.0
MEMORY_LIMIT_C = 85.0


def config_from_features(values):
    return StackConfig(**{
        name: float(value * scale)
        for (name, _, _, _, scale), value in zip(FEATURES, values, strict=True)
    })


def space_filling_splits(seed):
    generators = np.random.SeedSequence(seed).spawn(len(SPLIT_SIZES))
    return {
        split: qmc.scale(
            qmc.LatinHypercube(d=len(FEATURES), seed=np.random.default_rng(child)).random(size),
            LOWER,
            UPPER,
        )
        for (split, size), child in zip(SPLIT_SIZES.items(), generators, strict=True)
    }


def minimum_margin(result):
    # Positive means both temperature limits are satisfied.
    return min(
        LOGIC_LIMIT_C - result.peak_logic_temperature_c,
        MEMORY_LIMIT_C - result.peak_memory_temperature_c,
    )


def evaluate(config):
    # Reject numerically suspect runs rather than writing bad ML labels.
    result = simulate(config)
    expected_heat = config.logic_power + config.memory_power
    if (
        not np.isfinite(result.temperature).all()
        or not np.isclose(result.heat_generated, expected_heat, rtol=1e-8, atol=1e-10)
        or not np.isclose(result.heat_removed, expected_heat, rtol=1e-8, atol=1e-8)
    ):
        raise ValueError(f"Thermal solve failed quality checks: {config}")
    return result


def boundary_cases():
    # Find paired, in-range stress cases on either side of the limit.
    fractions = (
        (0.25, 0.25, 0.25, 0.25), (0.75, 0.25, 0.75, 0.75),
        (0.25, 0.75, 0.25, 0.75), (0.75, 0.75, 0.75, 0.25),
        (0.25, 0.25, 0.75, 0.75), (0.75, 0.25, 0.25, 0.75),
        (0.25, 0.75, 0.75, 0.25), (0.75, 0.75, 0.25, 0.25),
    )
    for fraction in fractions:
        rest = LOWER[1:] + np.array(fraction) * (UPPER[1:] - LOWER[1:])
        config = config_from_features([LOWER[0], *rest])

        def run(power):
            return evaluate(replace(config, logic_power=power))

        low, high = LOWER[0], UPPER[0]
        safe, hot = run(low), run(high)
        if not minimum_margin(safe) > 0 > minimum_margin(hot):
            raise ValueError(f"Study bounds do not bracket a thermal limit: {rest}")
        for _ in range(40):
            if high - low <= 0.5 and max(minimum_margin(safe), -minimum_margin(hot)) <= 1.0:
                break
            mid = (low + high) / 2
            result = run(mid)
            if minimum_margin(result) >= 0:
                low, safe = mid, result
            else:
                high, hot = mid, result
        else:
            raise ValueError(f"Thermal limit search did not converge: {rest}")
        yield np.array([low, *rest]), safe
        yield np.array([high, *rest]), hot
