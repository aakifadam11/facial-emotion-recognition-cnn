"""
Preprocessing and data-augmentation module.

Provides a function to build an augmentation layer (applied on-the-fly
during training) and a normalisation utility that scales pixel values
to [0, 1].
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import Config


def build_augmentation_layer(config: Config) -> keras.Sequential:
    """
    Build a Keras Sequential model that applies random data augmentations.

    The augmentations are only active during training (layer.training == True).

    Augmentations applied:
        - Random horizontal flip
        - Random rotation
        - Random zoom
        - Random width and height shift

    Args:
        config: Global Config instance with augmentation settings.

    Returns:
        A keras.Sequential model containing the augmentation layers.
    """
    augmentation_layers = []

    if config.HORIZONTAL_FLIP:
        augmentation_layers.append(
            layers.RandomFlip("horizontal", seed=config.RANDOM_SEED)
        )

    if config.ROTATION_RANGE > 0:
        max_angle = config.ROTATION_RANGE / 360.0  # RandomRotation expects fraction
        augmentation_layers.append(
            layers.RandomRotation(max_angle, seed=config.RANDOM_SEED)
        )

    if config.ZOOM_RANGE > 0:
        # RandomZoom: positive = zoom in, negative = zoom out
        augmentation_layers.append(
            layers.RandomZoom((-config.ZOOM_RANGE, config.ZOOM_RANGE),
                              seed=config.RANDOM_SEED)
        )

    if config.WIDTH_SHIFT_RANGE > 0 or config.HEIGHT_SHIFT_RANGE > 0:
        augmentation_layers.append(
            layers.RandomTranslation(
                config.HEIGHT_SHIFT_RANGE,
                config.WIDTH_SHIFT_RANGE,
                seed=config.RANDOM_SEED,
            )
        )

    if not augmentation_layers:
        # Return a no-op identity layer
        return keras.Sequential([layers.Lambda(lambda x: x)])

    return keras.Sequential(augmentation_layers)


def normalize_pixel_values(image: tf.Tensor) -> tf.Tensor:
    """
    Scale pixel values from [0, 255] to [0, 1].

    Args:
        image: A tensor of shape (..., H, W, C) with dtype float32.

    Returns:
        Normalised image tensor.
    """
    return image / 255.0


def build_preprocessing_pipeline(
    config: Config,
    apply_augmentation: bool = True,
) -> keras.Sequential:
    """
    Build a full preprocessing pipeline: augmentation + normalisation.

    Args:
        config: Global Config instance.
        apply_augmentation: If True, include augmentation layers.

    Returns:
        A keras.Sequential model.
    """
    layers_list = []

    if apply_augmentation and config.AUGMENTATION_ENABLED:
        layers_list.append(build_augmentation_layer(config))

    # Ensure float32 and normalise
    layers_list.append(layers.Rescaling(1.0 / 255.0))

    return keras.Sequential(layers_list)
