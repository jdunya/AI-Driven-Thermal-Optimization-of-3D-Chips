"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-11
Description:
This script is responsible for running the finite-element model once at the nominal
stack configuration and printing a summary of the resulting temperatures.
"""

from thermal_twin import StackConfig, simulate


def main() -> None:
    config = StackConfig()
    result = simulate(config)

    print("AI4Semi 3D thermal twin - nominal operating point")
    print(f"Logic power:                 {config.logic_power:.1f} W")
    print(f"Memory power:                {config.memory_power:.1f} W")
    print(f"Peak logic temperature:      {result.peak_logic_temperature_c:.2f} degC")
    print(f"Peak memory temperature:     {result.peak_memory_temperature_c:.2f} degC")
    print(f"Peak stack temperature:      {result.peak_stack_temperature_c:.2f} degC")
    print(f"Generated heat:              {result.heat_generated:.6f} W")
    print(f"Removed heat:                {result.heat_removed:.6f} W")
    print(f"Relative energy error:       {result.energy_balance_relative_error:.3e}")
    print(f"Degrees of freedom:          {result.degrees_of_freedom}")
    print(f"Assembly and solve time:     {result.solve_time_seconds:.3f} s")


if __name__ == "__main__":
    main()
