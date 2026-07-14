"""
Entry point for running multiple reproducibility experiments.

Trains the model with different random seeds, collects metrics,
computes mean, standard deviation, and 95% confidence interval.

Usage:
    python run_multiple_experiments.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import List, Dict, Any

import numpy as np

from src.config import get_config, Config
from src.train import train
from src.evaluate import evaluate
from src.utils import (
    set_seeds, append_row_to_csv, save_dict_to_csv,
    start_timer, stop_timer, format_time,
)


# Seeds to iterate over
SEEDS: List[int] = [42, 123, 2026]


def run_single_experiment(seed: int) -> Dict[str, Any]:
    """
    Train and evaluate the model for a given random seed.

    Args:
        seed: The random seed to use.

    Returns:
        Dictionary with evaluation metrics for this seed.
    """
    print("\n" + "#" * 60)
    print(f"  EXPERIMENT WITH SEED = {seed}")
    print("#" * 60)

    config = get_config(RANDOM_SEED=seed)

    # Train
    model, train_summary = train(config)

    # Evaluate
    metrics = evaluate(config, model=model, save_figures=True)
    metrics["seed"] = seed

    return metrics


def compute_statistics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute mean, std, and 95% CI across multiple experiment results.

    Args:
        results: List of metric dictionaries (one per experiment).

    Returns:
        Dictionary with aggregated statistics.
    """
    accuracies = [r["accuracy"] for r in results]
    precisions = [r["precision_weighted"] for r in results]
    recalls = [r["recall_weighted"] for r in results]
    f1s = [r["f1_weighted"] for r in results]

    n = len(results)
    stats: Dict[str, Any] = {}

    for name, values in [
        ("accuracy", accuracies),
        ("precision", precisions),
        ("recall", recalls),
        ("f1_weighted", f1s),
    ]:
        arr = np.array(values)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=0))  # population std
        se = std_val / np.sqrt(n) if n > 1 else 0.0
        ci_lower = mean_val - 1.96 * se
        ci_upper = mean_val + 1.96 * se

        stats[f"{name}_mean"] = round(mean_val, 4)
        stats[f"{name}_std"] = round(std_val, 4)
        stats[f"{name}_ci95_lower"] = round(ci_lower, 4)
        stats[f"{name}_ci95_upper"] = round(ci_upper, 4)

    return stats


def main() -> None:
    """Run all experiments, aggregate, and save results."""
    print("=" * 60)
    print("  MULTIPLE EXPERIMENTS - REPRODUCIBILITY ANALYSIS")
    print(f"  Seeds: {SEEDS}")
    print("=" * 60)

    total_timer = start_timer()
    all_results: List[Dict[str, Any]] = []

    for seed in SEEDS:
        result = run_single_experiment(seed)
        all_results.append(result)

        # Append per-seed row to cumulative CSV
        cumulative_path = os.path.join("results", "retest_results.csv")
        append_row_to_csv(result, cumulative_path)

    # Compute aggregate statistics
    stats = compute_statistics(all_results)

    print("\n" + "=" * 60)
    print("  AGGREGATE STATISTICS")
    print("=" * 60)
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("=" * 60)

    # Build final summary
    summary_rows = []
    for result in all_results:
        row = {
            "seed": result["seed"],
            "accuracy": result["accuracy"],
            "precision_weighted": result["precision_weighted"],
            "recall_weighted": result["recall_weighted"],
            "f1_weighted": result["f1_weighted"],
        }
        summary_rows.append(row)

    # Add aggregate row
    summary_rows.append({
        "seed": "MEAN",
        "accuracy": stats["accuracy_mean"],
        "precision_weighted": stats["precision_mean"],
        "recall_weighted": stats["recall_mean"],
        "f1_weighted": stats["f1_weighted_mean"],
    })
    summary_rows.append({
        "seed": "STD",
        "accuracy": stats["accuracy_std"],
        "precision_weighted": stats["precision_std"],
        "recall_weighted": stats["recall_std"],
        "f1_weighted": stats["f1_weighted_std"],
    })
    summary_rows.append({
        "seed": "95%CI_LOW",
        "accuracy": stats["accuracy_ci95_lower"],
        "precision_weighted": stats["precision_ci95_lower"],
        "recall_weighted": stats["recall_ci95_lower"],
        "f1_weighted": stats["f1_weighted_ci95_lower"],
    })
    summary_rows.append({
        "seed": "95%CI_HIGH",
        "accuracy": stats["accuracy_ci95_upper"],
        "precision_weighted": stats["precision_ci95_upper"],
        "recall_weighted": stats["recall_ci95_upper"],
        "f1_weighted": stats["f1_weighted_ci95_upper"],
    })

    # Write summary CSV
    import csv
    os.makedirs("results", exist_ok=True)
    summary_path = os.path.join("results", "retest_results.csv")
    fieldnames = ["seed", "accuracy", "precision_weighted",
                  "recall_weighted", "f1_weighted"]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    print(f"\n[INFO] Retest results saved to {summary_path}")

    total_elapsed = stop_timer(total_timer)
    print(f"[INFO] Total experiment time: {format_time(total_elapsed)}")
    print("[INFO] Multiple experiments completed successfully.")


if __name__ == "__main__":
    main()
