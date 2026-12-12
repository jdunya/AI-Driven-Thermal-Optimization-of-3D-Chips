"""
Author: Jayden Dunya
Class: ECE 8803
Date: 2026-11-15 
Description:
This script is responsible for training the temperature surrogates. It fits the ridge
baseline and Gaussian process models on the dataset, evaluates them on held-out
data, and saves the metrics, predictions, error plot, and trained model file.
"""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import matplotlib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from thermal_twin.dataset import FEATURE_COLUMNS, config_from_features, evaluate
from thermal_twin.surrogate import (
    fit_surrogates, predict_gp, regression_metrics, thermal_decisions, upper_multiplier,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/dataset"))
    parser.add_argument("--output", type=Path, default=Path("outputs/surrogate"))
    args = parser.parse_args()
    metadata = json.loads((args.dataset / "metadata.json").read_text(encoding="utf-8"))
    dataset_path = args.dataset / "thermal_dataset.csv"
    with dataset_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    target_columns = ("peak_logic_c", "peak_memory_c")
    limits = np.array([metadata["limits_c"][tier] for tier in ("logic", "memory")])
    split_names = ("train", "validation", "test", "corner", "boundary")
    features = [tuple(float(row[column]) for column in FEATURE_COLUMNS) for row in rows]
    if len(set(features)) != len(rows):
        raise ValueError("Dataset contains duplicate configurations")
    splits = {}
    for split in split_names:
        indices = [i for i, row in enumerate(rows) if row["split"] == split]
        if not indices or len(indices) != metadata["counts"][split]:
            raise ValueError(f"Unexpected row count for {split}")
        x = np.array([features[i] for i in indices])
        y = np.array([[float(rows[i][column]) for column in target_columns] for i in indices])
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"Non-finite data in {split}")
        splits[split] = (x, y, [rows[i]["sample_id"] for i in indices])
    if sum(len(x) for x, _, _ in splits.values()) != len(rows):
        raise ValueError("Unexpected split in dataset")

    with threadpool_limits(limits=1):
        run_experiment(args.output, splits, limits, sha256(dataset_path.read_bytes()).hexdigest())


def run_experiment(output, splits, limits, dataset_hash):
    train_x, train_y, _ = splits["train"]
    val_x, val_y, _ = splits["validation"]
    start = perf_counter()
    baseline, gps, selection = fit_surrogates(train_x, train_y, val_x, val_y)
    fit_seconds = perf_counter() - start
    val_mean, val_std = predict_gp(gps, val_x)
    multiplier = upper_multiplier(val_y, val_mean, val_std)

    metrics = {}
    predictions = []
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for split in ("test", "corner", "boundary"):
        x, actual, ids = splits[split]
        baseline_prediction = baseline.predict(x)
        mean, std = predict_gp(gps, x)
        upper = mean + multiplier * std
        metrics[split] = {
            "count": len(x),
            "baseline": regression_metrics(actual, baseline_prediction),
            "gp": regression_metrics(actual, mean),
            "nominal_95pct_marginal_interval_coverage": (np.abs(actual - mean) <= 1.96 * std).mean(axis=0).tolist(),
            "calibrated_joint_upper_coverage": float(np.all(actual <= upper, axis=1).mean()),
            "median_added_buffer_c": np.median(upper - mean, axis=0).tolist(),
            "decisions": {
                "baseline": thermal_decisions(actual, baseline_prediction, limits),
                "gp_mean": thermal_decisions(actual, mean, limits),
                "gp_buffered": thermal_decisions(actual, upper, limits),
            },
        }
        for i, sample_id in enumerate(ids):
            row = {"sample_id": sample_id, "split": split}
            for name, values in (("fem", actual), ("baseline", baseline_prediction),
                                 ("gp", mean), ("gp_std", std), ("gp_upper", upper)):
                row.update({f"{name}_logic_c": values[i, 0], f"{name}_memory_c": values[i, 1]})
            predictions.append(row)
        for i, ax in enumerate(axes):
            ax.scatter(actual[:, i], mean[:, i] - actual[:, i], label=split, s=14, alpha=0.75)

    for i, (ax, tier) in enumerate(zip(axes, ("Logic", "Memory"), strict=True)):
        ax.axhline(0, color="black", linewidth=0.7)
        ax.axvline(limits[i], color="gray", linestyle="--", linewidth=0.9)
        ax.set(title=tier, xlabel="FEM peak temperature (°C)")
    axes[0].set_ylabel("GP prediction minus FEM (°C)")
    axes[1].legend()

    # Time one design at a time on the same machine, including FEM mesh setup.
    test_x = splits["test"][0]
    evaluate(config_from_features(test_x[0]))
    predict_gp(gps, test_x[:1])
    fem_times, gp_times = [], []
    for point in test_x[:16]:
        start = perf_counter()
        evaluate(config_from_features(point))
        fem_times.append(perf_counter() - start)
        design = point.reshape(1, -1)
        for _ in range(10):
            start = perf_counter()
            predict_gp(gps, design)
            gp_times.append(perf_counter() - start)
    timing = {"fem_median_s": median(fem_times), "gp_median_s": median(gp_times),
              "single_design_speedup": median(fem_times) / median(gp_times), "fit_s": fit_seconds}
    kernels = [str(model[-1].kernel_) for model in gps]
    report = {"dataset_sha256": dataset_hash, "scikit_learn": sklearn.__version__,
              "target_order": ("logic", "memory"), "selection": selection, "fitted_kernels": kernels,
              "validation_upper_multiplier": multiplier, "timing": timing, "evaluation": metrics}

    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    fig.savefig(output / "held_out_errors.png", dpi=180)
    plt.close(fig)
    joblib.dump({"baseline": baseline, "gps": gps, "feature_columns": FEATURE_COLUMNS,
                 "limits_c": limits, "upper_multiplier": multiplier}, output / "models.joblib")
    print(f"Models: {selection['baseline']} and {selection['gp']}; buffer: {multiplier:.2f} GP std")
    for split, result in metrics.items():
        print(f"{split}: GP MAE {np.round(result['gp']['mae_c'], 3)} degC; {result['decisions']}")
    print(f"Single-design speedup: {timing['single_design_speedup']:.1f}x; outputs: {output.resolve()}")


if __name__ == "__main__":
    main()
