"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-12 
Description:
This script is responsible for generating the thermal dataset. It runs the seeded
design of experiments through the finite-element model, writes the CSV and study
metadata, and saves the thermal cross-section figure.
"""

import argparse
import csv
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import scipy
import skfem

from thermal_twin import StackConfig
from thermal_twin.dataset import (
    FEATURES, FEATURE_COLUMNS, LOGIC_LIMIT_C, LOWER, MEMORY_LIMIT_C, UPPER,
    boundary_cases, config_from_features, evaluate, minimum_margin, space_filling_splits,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_cross_sections(path):
    cases = (("Cool corner", [*LOWER[:3], *UPPER[3:]]),
             ("Hot corner", [*UPPER[:3], *LOWER[3:]]))
    slices = []
    for title, values in cases:
        config = config_from_features(values)
        result = evaluate(config)
        _, y, z = result.mesh_vertices
        center = np.isclose(result.mesh_vertices[0], 0)
        y_mm, z_mm = y[center] * 1e3, z[center] * 1e3
        order = np.lexsort((y_mm, z_mm))
        ys, zs = np.unique(y_mm), np.unique(z_mm)
        temperatures = (result.temperature[center][order] - 273.15).reshape(len(zs), len(ys))
        slices.append((title, config, ys, zs, temperatures))

    lo = min(temperatures.min() for *_, temperatures in slices)
    hi = max(temperatures.max() for *_, temperatures in slices)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    for ax, (title, config, ys, zs, temperatures) in zip(axes, slices, strict=True):
        mesh = ax.pcolormesh(ys, zs, temperatures, shading="gouraud", vmin=lo, vmax=hi, cmap="inferno")
        for edge in config.layer_edges[1:-1]:
            ax.axhline(edge * 1e3, color="white", linewidth=0.5, alpha=0.7)
        ax.set(title=title, xlabel="Lateral position (mm)")
    axes[0].set_ylabel("Height through stack (mm)")
    fig.colorbar(mesh, ax=axes, label="Temperature (°C)")
    fig.suptitle("Center cross-section of two simulated stack configurations")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("outputs/dataset"))
    args = parser.parse_args()

    rows = []
    mesh_deltas = {}
    mesh_disagreements = {}
    splits = space_filling_splits(args.seed)
    splits["corner"] = list(product(*zip(LOWER, UPPER, strict=True)))
    for split in (*splits, "boundary"):
        samples = (boundary_cases() if split == "boundary" else
                   ((values, evaluate(config_from_features(values))) for values in splits[split]))
        for index, (values, result) in enumerate(samples, start=1):
            sample_id = f"{split}-{index:03d}"
            margin = minimum_margin(result)
            if split in {"corner", "boundary"}:
                refined = evaluate(replace(config_from_features(values), xy_elements=12, elements_per_layer=3))
                mesh_deltas[sample_id] = max(
                    abs(result.peak_logic_temperature_c - refined.peak_logic_temperature_c),
                    abs(result.peak_memory_temperature_c - refined.peak_memory_temperature_c),
                )
                refined_margin = minimum_margin(refined)
                if (margin >= 0) != (refined_margin >= 0):
                    mesh_disagreements[sample_id] = [margin, refined_margin]
            rows.append({
                "sample_id": sample_id, "split": split,
                **dict(zip(FEATURE_COLUMNS, map(float, values), strict=True)),
                "peak_logic_c": result.peak_logic_temperature_c,
                "peak_memory_c": result.peak_memory_temperature_c,
                "minimum_margin_c": margin,
                "feasible": int(margin >= 0),
                "assembly_and_solve_s": result.solve_time_seconds,
                "energy_balance_relative_error": result.energy_balance_relative_error,
            })

    if len({tuple(row[name] for name in FEATURE_COLUMNS) for row in rows}) != len(rows):
        raise ValueError("Duplicate configurations would invalidate independent splits")
    counts = {split: sum(row["split"] == split for row in rows) for split in (*splits, "boundary")}
    feasible_counts = {split: sum(row["feasible"] for row in rows if row["split"] == split) for split in counts}
    metadata = {
        "seed": args.seed, "counts": counts, "feasible_counts": feasible_counts,
        "feature_columns": FEATURE_COLUMNS, "target_columns": ("peak_logic_c", "peak_memory_c"),
        "feature_ranges": {column: [low, high] for column, (_, _, low, high, _) in zip(FEATURE_COLUMNS, FEATURES, strict=True)},
        "limits_c": {"logic": LOGIC_LIMIT_C, "memory": MEMORY_LIMIT_C},
        "stack_defaults_si": asdict(StackConfig()),
        "stress_case_max_mesh_delta_c": max(mesh_deltas.values()),
        "stress_case_mesh_disagreements_c": mesh_disagreements,
        "max_energy_balance_relative_error": max(row["energy_balance_relative_error"] for row in rows),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-fem": skfem.__version__},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "thermal_dataset.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_cross_sections(args.output / "thermal_cross_sections.png")
    print(f"Generated {len(rows)} configurations in {args.output.resolve()}")
    print(f"Split sizes: {counts}; feasible: {feasible_counts}")
    print(f"Largest stress-case mesh difference: {max(mesh_deltas.values()):.3f} degC")
    print(f"Stress-case feasibility changes on refined mesh: {len(mesh_disagreements)}")


if __name__ == "__main__":
    main()
