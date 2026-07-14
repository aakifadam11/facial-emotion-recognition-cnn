"""
Data loading module.

Uses tf.keras.utils.image_dataset_from_directory to load images
organised in class-specific sub-folders and returns batched datasets
ready for training, validation, or testing.
"""

import os
from typing import Tuple, Optional

import tensorflow as tf
from tensorflow import keras

from src.config import Config


def build_dataset(
    directory: str,
    config: Config,
    shuffle: bool = True,
    seed: Optional[int] = None,
    image_size: Optional[int] = None,
) -> tf.data.Dataset:
    """
    Load images from *directory* as a batched tf.data.Dataset.

    Assumes the directory contains one sub-folder per class with images
    inside (the standard Keras image-folder layout).

    Args:
        directory: Path to the root class-folder directory.
        config: Global Config instance.
        shuffle: Whether to shuffle the dataset.
        seed: Random seed for shuffling.
        image_size: Override image size (defaults to config.IMAGE_SIZE).

    Returns:
        A batched and prefetched tf.data.Dataset.
    """
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Dataset directory not found: {directory}")

    size = image_size or config.IMAGE_SIZE

    ds = keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale" if config.NUM_CHANNELS == 1 else "rgb",
        image_size=(size, size),
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        seed=seed,
    )

    # Performance: cache in memory and prefetch next batches
    ds = ds.cache().prefetch(tf.data.AUTOTUNE)

    return ds


def load_train_dataset(
    config: Config,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """
    Load the training split.

    Args:
        config: Global Config instance.
        seed: Random seed.

    Returns:
        Batched training dataset.
    """
    return build_dataset(config.get_train_path(), config, shuffle=True, seed=seed)


def load_validation_dataset(
    config: Config,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """
    Load the validation split.

    Args:
        config: Global Config instance.
        seed: Random seed.

    Returns:
        Batched validation dataset.
    """
    return build_dataset(config.get_validation_path(), config, shuffle=False, seed=seed)


def load_test_dataset(
    config: Config,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """
    Load the test split.

    Args:
        config: Global Config instance.
        seed: Random seed.

    Returns:
        Batched test dataset.
    """
    return build_dataset(config.get_test_path(), config, shuffle=False, seed=seed)


def get_dataset_info(
    directory: str,
    config: Config,
) -> dict:
    """
    Return basic metadata about a dataset directory.

    Args:
        directory: Path to the root class-folder directory.
        config: Global Config instance.

    Returns:
        Dictionary with keys: num_classes, total_images, class_names, class_counts.
    """
    ds = build_dataset(directory, config, shuffle=False)
    class_names = ds.class_names
    num_classes = len(class_names)
    total_images = ds.cardinality().numpy()
    # cardinality returns number of batches; approximate total
    if total_images > 0:
        total_images = int(total_images * config.BATCH_SIZE)
    return {
        "num_classes": num_classes,
        "total_images (approx)": total_images,
        "class_names": class_names,
    }
