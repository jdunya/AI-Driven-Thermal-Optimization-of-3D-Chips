"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-13
Description:
This module is responsible for testing the finite-element model: ambient temperature
at zero power, heating under load, energy conservation, mesh stability, and
rejection of invalid active regions.
"""

from dataclasses import replace

import pytest

from thermal_twin import StackConfig, simulate


@pytest.fixture(scope="module")
def nominal_result():
    return simulate(StackConfig(xy_elements=5, elements_per_layer=1))


def test_zero_power_returns_ambient_temperature():
    config = StackConfig(
        logic_power=0.0,
        memory_power=0.0,
        xy_elements=4,
        elements_per_layer=1,
    )
    result = simulate(config)

    assert result.peak_stack_temperature == pytest.approx(config.ambient_temperature, abs=1.0e-7)
    assert result.heat_generated == pytest.approx(0.0, abs=1.0e-10)


def test_powered_stack_is_above_ambient(nominal_result):
    ambient = StackConfig().ambient_temperature
    assert nominal_result.peak_logic_temperature > ambient
    assert nominal_result.peak_memory_temperature > ambient


def test_increasing_logic_power_increases_logic_temperature():
    base = StackConfig(xy_elements=4, elements_per_layer=1)
    low = simulate(replace(base, logic_power=30.0))
    high = simulate(replace(base, logic_power=60.0))

    assert high.peak_logic_temperature > low.peak_logic_temperature


def test_energy_is_conserved(nominal_result):
    assert nominal_result.heat_generated == pytest.approx(80.0, rel=1.0e-10)
    assert nominal_result.energy_balance_relative_error < 1.0e-8


def test_mesh_is_stable_when_source_edges_align_with_grid():
    result = simulate(StackConfig(xy_elements=10, elements_per_layer=3))

    assert result.heat_generated == pytest.approx(80.0, rel=1.0e-10)
    assert result.energy_balance_relative_error < 1.0e-8
    assert result.peak_stack_temperature_c < 200.0


def test_invalid_active_region_is_rejected():
    with pytest.raises(ValueError, match="active widths"):
        simulate(StackConfig(logic_active_width=20.0e-3))
