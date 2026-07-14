"""
Evaluation module.

Computes classification metrics (accuracy, precision, recall, F1),
generates a confusion matrix, and saves all results to disk.
"""

import os
from typing import Dict, Any, Tuple, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.config import Config
from src.data_loader import load_test_dataset
from src.utils import save_dict_to_csv


def load_trained_model(config: Config) -> keras.Model:
    """
    Load a previously saved Keras model from disk.

    Args:
        config: Global Config instance.

    Returns:
        Loaded keras.Model.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not os.path.isfile(config.MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"No model found at {config.MODEL_SAVE_PATH}. "
            "Run training first."
        )
    return keras.models.load_model(config.MODEL_SAVE_PATH)


def get_predictions(
    model: keras.Model,
    dataset: tf.data.Dataset,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate predictions for all batches in a dataset.

    Args:
        model: Trained Keras model.
        dataset: A batched tf.data.Dataset.

    Returns:
        Tuple of (y_true, y_pred) as numpy arrays of integer class indices.
    """
    y_true_list = []
    y_pred_list = []

    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_pred_list.extend(np.argmax(preds, axis=1))
        y_true_list.extend(np.argmax(labels.numpy(), axis=1))

    return np.array(y_true_list), np.array(y_pred_list)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    save_path: str,
    title: str = "Confusion Matrix",
) -> None:
    """
    Plot and save a confusion matrix heatmap.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.
        class_names: List of human-readable class names.
        save_path: File path for the saved PNG.
        title: Plot title.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_normalized, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Annotate each cell with the count and percentage
    thresh = cm_normalized.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i,
                f"{cm[i, j]}\n({cm_normalized[i, j]:.2f})",
                ha="center", va="center",
                color="white" if cm_normalized[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confusion matrix saved to {save_path}")


def evaluate(
    config: Config,
    model: Optional[keras.Model] = None,
    save_figures: bool = True,
) -> Dict[str, Any]:
    """
    Full evaluation pipeline.

    Steps:
        1. Load model (if not provided).
        2. Load test dataset.
        3. Generate predictions.
        4. Compute metrics: accuracy, precision, recall, F1.
        5. Print and save the classification report.
        6. Save the confusion matrix as a PNG.
        7. Return results dictionary.

    Args:
        config: Global Config instance.
        model: Pre-loaded model (optional; loaded from disk if None).
        save_figures: Whether to save the confusion matrix PNG.

    Returns:
        Dictionary containing all evaluation metrics.
    """
    print("=" * 60)
    print("  FACIAL EMOTION RECOGNITION - EVALUATION")
    print("=" * 60)

    # 1. Model
    if model is None:
        model = load_trained_model(config)

    # 2. Test data
    print("[INFO] Loading test dataset ...")
    test_ds = load_test_dataset(config, seed=config.RANDOM_SEED)
    print(f"[INFO] Test batches: {test_ds.cardinality().numpy()}")

    # 3. Predictions
    print("[INFO] Generating predictions ...")
    y_true, y_pred = get_predictions(model, test_ds)
    print(f"[INFO] Total test samples: {len(y_true)}")

    # 4. Metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Per-class metrics
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    report_str = classification_report(
        y_true, y_pred,
        target_names=config.CLASS_NAMES,
        zero_division=0,
    )

    # 5. Print
    print("\n--- Classification Report ---")
    print(report_str)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision (weighted): {precision:.4f}")
    print(f"Recall (weighted):    {recall:.4f}")
    print(f"F1-score (weighted):  {f1:.4f}")
    print(f"Precision (macro):    {precision_macro:.4f}")
    print(f"Recall (macro):       {recall_macro:.4f}")
    print(f"F1-score (macro):     {f1_macro:.4f}")

    # 6. Save results
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    # Save classification report to text file
    report_path = os.path.join(config.RESULTS_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Classification Report\n")
        f.write("=" * 60 + "\n")
        f.write(report_str)
        f.write(f"\nAccuracy:  {accuracy:.4f}\n")
        f.write(f"Precision (weighted): {precision:.4f}\n")
        f.write(f"Recall (weighted):    {recall:.4f}\n")
        f.write(f"F1-score (weighted):  {f1:.4f}\n")
    print(f"[INFO] Classification report saved to {report_path}")

    # Save metrics CSV
    metrics = {
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision, 4),
        "recall_weighted": round(recall, 4),
        "f1_weighted": round(f1, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "num_samples": len(y_true),
        "seed": config.RANDOM_SEED,
    }
    metrics_path = os.path.join(config.RESULTS_DIR, "evaluation_metrics.csv")
    save_dict_to_csv(metrics, metrics_path)
    print(f"[INFO] Evaluation metrics saved to {metrics_path}")

    # 7. Confusion matrix figure
    if save_figures:
        cm_path = os.path.join(config.FIGURES_DIR, "confusion_matrix.png")
        plot_confusion_matrix(y_true, y_pred, config.CLASS_NAMES, cm_path)

    print("=" * 60)
    return metrics
