"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-12
Description:
This module is responsible for marking thermal_twin as a package and exposing its
public interface: the stack configuration, simulation result, and simulate function.
"""

from .model import SimulationResult, StackConfig, simulate

__all__ = ["SimulationResult", "StackConfig", "simulate"]
