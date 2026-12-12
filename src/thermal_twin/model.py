"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-11
Description:
This module is responsible for the steady-state finite-element thermal model of the
layered logic-on-memory chip stack. It defines the stack configuration and result
data classes, builds the mesh, and solves for peak logic and memory temperatures.
All dimensions are in meters, powers in watts, conductivities in W/(m K),
convection coefficients in W/(m^2 K), and temperatures in kelvin.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from skfem import Basis, BilinearForm, ElementTetP1, FacetBasis, Functional, LinearForm, MeshTet, asm, solve
from skfem.helpers import dot, grad


@dataclass(frozen=True)
class StackConfig:
    # Geometry, materials, operating point, and mesh resolution.

    width: float = 10.0e-3
    depth: float = 10.0e-3

    substrate_thickness: float = 0.50e-3
    memory_thickness: float = 0.10e-3
    bond_thickness: float = 0.02e-3
    logic_thickness: float = 0.10e-3
    tim_thickness: float = 0.10e-3
    spreader_thickness: float = 0.50e-3

    substrate_conductivity: float = 30.0
    memory_conductivity: float = 130.0
    bond_conductivity: float = 3.0
    logic_conductivity: float = 130.0
    tim_conductivity: float = 5.0
    spreader_conductivity: float = 390.0

    logic_power: float = 60.0
    memory_power: float = 20.0
    logic_active_width: float = 6.0e-3
    logic_active_depth: float = 6.0e-3
    memory_active_width: float = 8.0e-3
    memory_active_depth: float = 8.0e-3

    ambient_temperature: float = 298.15
    convection_coefficient: float = 10_000.0

    xy_elements: int = 8
    elements_per_layer: int = 2

    def validate(self) -> None:
        positive = {
            "width": self.width,
            "depth": self.depth,
            "logic_active_width": self.logic_active_width,
            "logic_active_depth": self.logic_active_depth,
            "memory_active_width": self.memory_active_width,
            "memory_active_depth": self.memory_active_depth,
            "convection_coefficient": self.convection_coefficient,
        }
        for name, value in positive.items():
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")

        if self.logic_power < 0.0 or self.memory_power < 0.0:
            raise ValueError("powers cannot be negative")
        if self.logic_active_width > self.width or self.memory_active_width > self.width:
            raise ValueError("active widths cannot exceed the stack width")
        if self.logic_active_depth > self.depth or self.memory_active_depth > self.depth:
            raise ValueError("active depths cannot exceed the stack depth")
        if self.xy_elements < 2 or self.elements_per_layer < 1:
            raise ValueError("mesh resolution is too small")

        material_values = (
            self.substrate_thickness,
            self.memory_thickness,
            self.bond_thickness,
            self.logic_thickness,
            self.tim_thickness,
            self.spreader_thickness,
            self.substrate_conductivity,
            self.memory_conductivity,
            self.bond_conductivity,
            self.logic_conductivity,
            self.tim_conductivity,
            self.spreader_conductivity,
        )
        if any(value <= 0.0 for value in material_values):
            raise ValueError("layer thicknesses and conductivities must be positive")

    @property
    def layer_edges(self) -> NDArray[np.float64]:
        return np.cumsum(
            [
                0.0,
                self.substrate_thickness,
                self.memory_thickness,
                self.bond_thickness,
                self.logic_thickness,
                self.tim_thickness,
                self.spreader_thickness,
            ]
        )


@dataclass(frozen=True)
class SimulationResult:
    # Temperatures and validation quantities from one solver run.

    peak_logic_temperature: float
    peak_memory_temperature: float
    peak_stack_temperature: float
    heat_generated: float
    heat_removed: float
    energy_balance_relative_error: float
    solve_time_seconds: float
    degrees_of_freedom: int
    mesh_vertices: NDArray[np.float64]
    temperature: NDArray[np.float64]

    @property
    def peak_logic_temperature_c(self) -> float:
        return self.peak_logic_temperature - 273.15

    @property
    def peak_memory_temperature_c(self) -> float:
        return self.peak_memory_temperature - 273.15

    @property
    def peak_stack_temperature_c(self) -> float:
        return self.peak_stack_temperature - 273.15


def _axis_nodes(length: float, elements: int, active_lengths: tuple[float, ...]) -> NDArray[np.float64]:
    nodes = list(np.linspace(-length / 2.0, length / 2.0, elements + 1))
    for active_length in active_lengths:
        nodes.extend([-active_length / 2.0, active_length / 2.0])
    # Active-region edges can coincide with regular grid lines but differ by a
    # few floating-point bits.  Merge them to avoid near-zero-width elements.
    return np.unique(np.round(np.asarray(nodes, dtype=float), decimals=15))


def _z_nodes(config: StackConfig) -> NDArray[np.float64]:
    nodes: list[float] = []
    edges = config.layer_edges
    for lower, upper in zip(edges[:-1], edges[1:]):
        segment = np.linspace(lower, upper, config.elements_per_layer + 1)
        nodes.extend(segment if not nodes else segment[1:])
    return np.array(nodes, dtype=float)


def simulate(config: StackConfig = StackConfig()) -> SimulationResult:
    # Solve the steady-state temperature field for one stack configuration.

    config.validate()
    x_nodes = _axis_nodes(
        config.width,
        config.xy_elements,
        (config.logic_active_width, config.memory_active_width),
    )
    y_nodes = _axis_nodes(
        config.depth,
        config.xy_elements,
        (config.logic_active_depth, config.memory_active_depth),
    )
    z_nodes = _z_nodes(config)

    mesh = MeshTet.init_tensor(x_nodes, y_nodes, z_nodes)
    element = ElementTetP1()
    basis = Basis(mesh, element)
    edges = config.layer_edges

    conductivities = np.array(
        [
            config.substrate_conductivity,
            config.memory_conductivity,
            config.bond_conductivity,
            config.logic_conductivity,
            config.tim_conductivity,
            config.spreader_conductivity,
        ]
    )

    memory_volume = config.memory_active_width * config.memory_active_depth * config.memory_thickness
    logic_volume = config.logic_active_width * config.logic_active_depth * config.logic_thickness
    memory_heat_density = config.memory_power / memory_volume
    logic_heat_density = config.logic_power / logic_volume

    def layer_values(z: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
        indices = np.searchsorted(edges[1:-1], z, side="right")
        return values[indices]

    @BilinearForm
    def conduction(u, v, w):
        conductivity = layer_values(w.x[2], conductivities)
        return conductivity * dot(grad(u), grad(v))

    @LinearForm
    def heat_source(v, w):
        x, y, z = w.x
        in_memory = (
            (z >= edges[1])
            & (z <= edges[2])
            & (np.abs(x) <= config.memory_active_width / 2.0)
            & (np.abs(y) <= config.memory_active_depth / 2.0)
        )
        in_logic = (
            (z >= edges[3])
            & (z <= edges[4])
            & (np.abs(x) <= config.logic_active_width / 2.0)
            & (np.abs(y) <= config.logic_active_depth / 2.0)
        )
        density = memory_heat_density * in_memory + logic_heat_density * in_logic
        return density * v

    top_facets = mesh.facets_satisfying(lambda x: np.isclose(x[2], edges[-1]))
    top_basis = FacetBasis(mesh, element, facets=top_facets)

    @BilinearForm
    def convection(u, v, _w):
        return config.convection_coefficient * u * v

    @LinearForm
    def ambient_load(v, _w):
        return config.convection_coefficient * config.ambient_temperature * v

    start = perf_counter()
    matrix = asm(conduction, basis) + asm(convection, top_basis)
    load = asm(heat_source, basis) + asm(ambient_load, top_basis)
    temperature = solve(matrix, load)
    solve_time = perf_counter() - start

    @Functional
    def generated_heat(w):
        x, y, z = w.x
        in_memory = (
            (z >= edges[1])
            & (z <= edges[2])
            & (np.abs(x) <= config.memory_active_width / 2.0)
            & (np.abs(y) <= config.memory_active_depth / 2.0)
        )
        in_logic = (
            (z >= edges[3])
            & (z <= edges[4])
            & (np.abs(x) <= config.logic_active_width / 2.0)
            & (np.abs(y) <= config.logic_active_depth / 2.0)
        )
        return memory_heat_density * in_memory + logic_heat_density * in_logic

    @Functional
    def removed_heat(w):
        return config.convection_coefficient * (w.u - config.ambient_temperature)

    heat_generated = float(asm(generated_heat, basis))
    heat_removed = float(asm(removed_heat, top_basis, u=temperature))
    denominator = max(abs(heat_generated), 1.0e-12)
    energy_error = abs(heat_generated - heat_removed) / denominator

    coordinates = basis.doflocs
    z_coordinates = coordinates[2]
    tolerance = 1.0e-12
    memory_nodes = (z_coordinates >= edges[1] - tolerance) & (z_coordinates <= edges[2] + tolerance)
    logic_nodes = (z_coordinates >= edges[3] - tolerance) & (z_coordinates <= edges[4] + tolerance)

    return SimulationResult(
        peak_logic_temperature=float(np.max(temperature[logic_nodes])),
        peak_memory_temperature=float(np.max(temperature[memory_nodes])),
        peak_stack_temperature=float(np.max(temperature)),
        heat_generated=heat_generated,
        heat_removed=heat_removed,
        energy_balance_relative_error=energy_error,
        solve_time_seconds=solve_time,
        degrees_of_freedom=basis.N,
        mesh_vertices=coordinates.copy(),
        temperature=np.asarray(temperature).copy(),
    )
