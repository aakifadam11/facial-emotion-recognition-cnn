"""
Visualization module.

Generates publication-ready figures for training curves (accuracy, loss)
and the confusion matrix, suitable for a research report.
"""

import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import Config


def plot_training_curves(
    history: Dict[str, List[float]],
    config: Config,
    save: bool = True,
) -> None:
    """
    Plot training & validation accuracy and loss curves.

    Saves two separate figures:
        - accuracy.png  (training + validation accuracy)
        - loss.png      (training + validation loss)

    Args:
        history: Dictionary containing 'accuracy', 'val_accuracy',
                 'loss', 'val_loss' as lists of floats.
        config: Global Config instance.
        save: Whether to save figures to disk.
    """
    epochs = list(range(1, len(history["loss"]) + 1))

    # --- Accuracy ---
    fig_acc, ax_acc = plt.subplots(figsize=(8, 5))
    ax_acc.plot(epochs, history["accuracy"], "b-o", markersize=3,
                label="Training Accuracy")
    ax_acc.plot(epochs, history["val_accuracy"], "r-s", markersize=3,
                label="Validation Accuracy")
    ax_acc.set_title("Model Accuracy", fontsize=14, fontweight="bold")
    ax_acc.set_xlabel("Epoch", fontsize=12)
    ax_acc.set_ylabel("Accuracy", fontsize=12)
    ax_acc.legend(fontsize=11)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.set_ylim(0, 1.05)
    plt.tight_layout()

    if save:
        path = os.path.join(config.FIGURES_DIR, "accuracy.png")
        os.makedirs(config.FIGURES_DIR, exist_ok=True)
        fig_acc.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig_acc)
        print(f"[INFO] Accuracy plot saved to {path}")

    # --- Loss ---
    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
    ax_loss.plot(epochs, history["loss"], "b-o", markersize=3,
                 label="Training Loss")
    ax_loss.plot(epochs, history["val_loss"], "r-s", markersize=3,
                 label="Validation Loss")
    ax_loss.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax_loss.set_xlabel("Epoch", fontsize=12)
    ax_loss.set_ylabel("Loss", fontsize=12)
    ax_loss.legend(fontsize=11)
    ax_loss.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(config.FIGURES_DIR, "loss.png")
        fig_loss.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig_loss)
        print(f"[INFO] Loss plot saved to {path}")


def plot_combined_curves(
    history: Dict[str, List[float]],
    config: Config,
    save: bool = True,
) -> None:
    """
    Plot accuracy and loss in a single 2-panel figure.

    Saves to 'training_curves.png'.

    Args:
        history: Dictionary with training history keys.
        config: Global Config instance.
        save: Whether to save to disk.
    """
    epochs = list(range(1, len(history["loss"]) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy panel
    ax1.plot(epochs, history["accuracy"], "b-o", markersize=3,
             label="Training Accuracy")
    ax1.plot(epochs, history["val_accuracy"], "r-s", markersize=3,
             label="Validation Accuracy")
    ax1.set_title("Accuracy", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)

    # Loss panel
    ax2.plot(epochs, history["loss"], "b-o", markersize=3,
             label="Training Loss")
    ax2.plot(epochs, history["val_loss"], "r-s", markersize=3,
             label="Validation Loss")
    ax2.set_title("Loss", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Training Curves", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        path = os.path.join(config.FIGURES_DIR, "training_curves.png")
        os.makedirs(config.FIGURES_DIR, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Combined training curves saved to {path}")


def generate_all_figures(
    config: Config,
    history_csv: Optional[str] = None,
) -> None:
    """
    Generate all report figures from a saved training history CSV.

    Args:
        config: Global Config instance.
        history_csv: Path to the CSV file. Defaults to config.HISTORY_CSV.
    """
    csv_path = history_csv or config.HISTORY_CSV
    if not os.path.isfile(csv_path):
        print(f"[WARNING] History CSV not found at {csv_path}. "
              "Skipping figure generation.")
        return

    import csv
    history: Dict[str, List[float]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in row:
                if key not in history:
                    history[key] = []
                try:
                    history[key].append(float(row[key]))
                except ValueError:
                    pass

    required_keys = {"accuracy", "val_accuracy", "loss", "val_loss"}
    if not required_keys.issubset(history.keys()):
        print(f"[WARNING] History CSV missing required columns: "
              f"{required_keys - set(history.keys())}")
        return

    plot_training_curves(history, config, save=True)
    plot_combined_curves(history, config, save=True)
    print("[INFO] All figures generated successfully.")
