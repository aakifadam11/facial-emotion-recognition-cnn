"""
Training module.

Orchestrates the full training pipeline: data loading, preprocessing,
model construction, callback setup, and training execution.
"""

import os
from typing import Tuple, Dict, Any

import tensorflow as tf
from tensorflow import keras

from src.config import Config
from src.data_loader import load_train_dataset, load_validation_dataset
from src.preprocessing import build_augmentation_layer, normalize_pixel_values
from src.model import build_model
from src.utils import (
    set_seeds, start_timer, stop_timer, format_time,
    save_dict_to_csv,
)


def build_callbacks(config: Config) -> list:
    """
    Create the list of Keras callbacks used during training.

    Callbacks:
        - EarlyStopping on validation loss
        - ModelCheckpoint saving the best model
        - ReduceLROnPlateau reducing LR on plateau

    Args:
        config: Global Config instance.

    Returns:
        List of keras.callbacks.Callback instances.
    """
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            min_delta=config.EARLY_STOPPING_MIN_DELTA,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=config.MODEL_SAVE_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
    return callbacks


def apply_augmentation_to_dataset(
    dataset: tf.data.Dataset,
    config: Config,
) -> tf.data.Dataset:
    """
    Wrap a tf.data.Dataset so that augmentation layers are applied per-batch.

    The augmentation layers are built and called inside a tf.function
    so they run on the GPU / inside the data pipeline.

    Args:
        dataset: Raw dataset (not yet augmented).
        config: Global Config instance.

    Returns:
        Dataset with augmentation applied on-the-fly.
    """
    if not config.AUGMENTATION_ENABLED:
        return dataset

    aug_layer = build_augmentation_layer(config)

    @tf.function
    def augment(image, label):
        image = aug_layer(image, training=True)
        return image, label

    return dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)


def train(config: Config) -> Tuple[keras.Model, Dict[str, Any]]:
    """
    Run the full training pipeline.

    Steps:
        1. Set random seeds.
        2. Load training and validation datasets.
        3. Apply augmentation to the training set.
        4. Build (and compile) the CNN model.
        5. Train with callbacks.
        6. Save training history to CSV.
        7. Return the trained model and summary dict.

    Args:
        config: Global Config instance.

    Returns:
        Tuple of (trained model, summary dictionary).
    """
    print("=" * 60)
    print("  FACIAL EMOTION RECOGNITION - TRAINING")
    print("=" * 60)

    # 1. Seeds
    set_seeds(config.RANDOM_SEED)
    print(f"[INFO] Random seed set to {config.RANDOM_SEED}")

    # 2. Data
    print("[INFO] Loading training dataset ...")
    train_ds = load_train_dataset(config, seed=config.RANDOM_SEED)
    print(f"[INFO] Training batches: {train_ds.cardinality().numpy()}")

    print("[INFO] Loading validation dataset ...")
    val_ds = load_validation_dataset(config, seed=config.RANDOM_SEED)
    print(f"[INFO] Validation batches: {val_ds.cardinality().numpy()}")

    # 3. Augmentation
    if config.AUGMENTATION_ENABLED:
        print("[INFO] Applying data augmentation to training set ...")
        train_ds = apply_augmentation_to_dataset(train_ds, config)

    # 4. Model
    print("[INFO] Building CNN model ...")
    model = build_model(config)

    # Print model summary to a file
    summary_path = os.path.join(config.RESULTS_DIR, "model_summary.txt")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda x: f.write(x + "\n"))
    model.summary()
    print(f"[INFO] Model summary saved to {summary_path}")

    # 5. Callbacks
    callbacks = build_callbacks(config)

    # 6. Train
    print("[INFO] Starting training ...")
    timer = start_timer()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    elapsed = stop_timer(timer)
    print(f"[INFO] Training completed in {format_time(elapsed)}")

    # 7. Save history
    history_dict = history.history
    history_dict["elapsed_seconds"] = elapsed

    # Save per-epoch CSV
    import csv
    os.makedirs(config.LOG_DIR, exist_ok=True)
    with open(config.HISTORY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history_dict.keys())
        writer.writeheader()
        for i in range(len(history_dict["loss"])):
            row = {k: history_dict[k][i] for k in history_dict if k != "elapsed_seconds"}
            row["elapsed_seconds"] = elapsed
            writer.writerow(row)

    print(f"[INFO] Training history saved to {config.HISTORY_CSV}")

    # Summary
    summary: Dict[str, Any] = {
        "seed": config.RANDOM_SEED,
        "epochs_run": len(history_dict["loss"]),
        "final_train_loss": round(history_dict["loss"][-1], 4),
        "final_val_loss": round(history_dict["val_loss"][-1], 4),
        "final_train_accuracy": round(history_dict["accuracy"][-1], 4),
        "final_val_accuracy": round(history_dict["val_accuracy"][-1], 4),
        "best_val_accuracy": round(max(history_dict["val_accuracy"]), 4),
        "training_time_seconds": elapsed,
        "model_path": config.MODEL_SAVE_PATH,
    }

    # Save summary CSV
    summary_path = os.path.join(config.RESULTS_DIR, "training_summary.csv")
    save_dict_to_csv(summary, summary_path)
    print(f"[INFO] Training summary saved to {summary_path}")

    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("=" * 60)

    return model, summary
