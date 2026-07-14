"""
Configuration module for the Facial Emotion Recognition project.

Centralizes all hyperparameters, paths, and settings in a single dataclass.
Modify values here before running experiments.
"""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    """Main configuration class for the emotion recognition pipeline."""

    # --- Reproducibility ---
    RANDOM_SEED: int = 42

    # --- Dataset ---
    DATASET_PATH: str = os.path.join("dataset")
    IMAGE_SIZE: int = 48
    NUM_CHANNELS: int = 1
    NUM_CLASSES: int = 7
    CLASS_NAMES: List[str] = field(default_factory=lambda: [
        "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"
    ])

    # --- Training ---
    BATCH_SIZE: int = 32
    EPOCHS: int = 20
    LEARNING_RATE: float = 0.001
    VALIDATION_SPLIT: float = 0.0  # 0 means use the validation folder directly

    # --- Data Augmentation ---
    AUGMENTATION_ENABLED: bool = True
    ROTATION_RANGE: float = 15.0
    ZOOM_RANGE: float = 0.15
    HORIZONTAL_FLIP: bool = True
    WIDTH_SHIFT_RANGE: float = 0.1
    HEIGHT_SHIFT_RANGE: float = 0.1

    # --- Callbacks ---
    EARLY_STOPPING_PATIENCE: int = 5
    EARLY_STOPPING_MIN_DELTA: float = 0.001
    REDUCE_LR_PATIENCE: int = 3
    REDUCE_LR_FACTOR: float = 0.5

    # --- Paths (derived) ---
    MODEL_SAVE_PATH: str = os.path.join("models", "best_model.keras")
    LOG_DIR: str = os.path.join("logs")
    RESULTS_DIR: str = os.path.join("results")
    FIGURES_DIR: str = os.path.join("figures")
    HISTORY_CSV: str = os.path.join("logs", "training_history.csv")

    def get_train_path(self) -> str:
        """Return the absolute path to the training directory."""
        return os.path.join(self.DATASET_PATH, "train")

    def get_validation_path(self) -> str:
        """Return the absolute path to the validation directory."""
        return os.path.join(self.DATASET_PATH, "validation")

    def get_test_path(self) -> str:
        """Return the absolute path to the test directory."""
        return os.path.join(self.DATASET_PATH, "test")

    def ensure_directories(self) -> None:
        """Create all required output directories if they do not exist."""
        dirs = [
            self.DATASET_PATH,
            os.path.dirname(self.MODEL_SAVE_PATH),
            self.LOG_DIR,
            self.RESULTS_DIR,
            self.FIGURES_DIR,
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)


def get_config(**overrides) -> Config:
    """
    Return a Config instance with optional attribute overrides.

    Args:
        **overrides: Keyword arguments matching Config field names.

    Returns:
        A Config instance with the specified overrides applied.
    """
    config = Config()
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            raise ValueError(f"Unknown config parameter: {key}")
    config.ensure_directories()
    return config
