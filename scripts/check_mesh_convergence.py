"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-12 
Description:
This script is responsible for checking mesh convergence. It reruns the finite-element
model at increasing mesh resolutions and reports peak temperatures, degrees of
freedom, and solve time at each level.
"""

from thermal_twin import StackConfig, simulate


def main() -> None:
    print("xy elements | layer elements | DOF  | logic degC | memory degC | solve s")
    print("------------+----------------+------+------------+-------------+--------")
    for xy_elements, layer_elements in ((4, 1), (6, 2), (8, 2), (10, 3), (12, 3)):
        result = simulate(
            StackConfig(
                xy_elements=xy_elements,
                elements_per_layer=layer_elements,
            )
        )
        print(
            f"{xy_elements:11d} | {layer_elements:14d} | "
            f"{result.degrees_of_freedom:4d} | "
            f"{result.peak_logic_temperature_c:10.3f} | "
            f"{result.peak_memory_temperature_c:11.3f} | "
            f"{result.solve_time_seconds:7.3f}"
        )


if __name__ == "__main__":
    main()
