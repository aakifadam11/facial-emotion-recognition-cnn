"""
Prediction module for single images.

Loads a trained model, preprocesses an input image, and outputs the
predicted emotion with its confidence score.
"""

import os
from typing import Tuple

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.config import Config
from src.utils import set_seeds


def preprocess_image(image_path: str, config: Config) -> np.ndarray:
    """
    Load an image from disk and prepare it for model input.

    Steps:
        1. Read image in grayscale.
        2. Resize to (IMAGE_SIZE, IMAGE_SIZE).
        3. Normalize pixel values to [0, 1].
        4. Add batch and channel dimensions -> (1, H, W, 1).

    Args:
        image_path: File path to the input image.
        config: Global Config instance.

    Returns:
        Preprocessed numpy array ready for model.predict().

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the image cannot be read.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Read in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Resize
    img = cv2.resize(img, (config.IMAGE_SIZE, config.IMAGE_SIZE))

    # Normalize to [0, 1]
    img = img.astype("float32") / 255.0

    # Add dimensions: (1, H, W, 1)
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)

    return img


def predict_emotion(
    image_path: str,
    config: Config,
    model: keras.Model | None = None,
) -> Tuple[str, float, dict]:
    """
    Predict the facial emotion for a single image.

    Args:
        image_path: Path to the input image file.
        config: Global Config instance.
        model: Pre-loaded model (loaded from disk if None).

    Returns:
        Tuple of (predicted_emotion_label, confidence_score, all_probabilities).
    """
    set_seeds(config.RANDOM_SEED)

    # Load model
    if model is None:
        if not os.path.isfile(config.MODEL_SAVE_PATH):
            raise FileNotFoundError(
                f"No model found at {config.MODEL_SAVE_PATH}. "
                "Run training first."
            )
        model = keras.models.load_model(config.MODEL_SAVE_PATH)

    # Preprocess
    img = preprocess_image(image_path, config)

    # Predict
    predictions = model.predict(img, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    predicted_label = config.CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index])

    all_probs = {
        name: round(float(prob), 4)
        for name, prob in zip(config.CLASS_NAMES, predictions)
    }

    return predicted_label, confidence, all_probs


def print_prediction(
    predicted_label: str,
    confidence: float,
    all_probs: dict,
    image_path: str,
) -> None:
    """
    Pretty-print the prediction results to the console.

    Args:
        predicted_label: Name of the predicted emotion.
        confidence: Confidence score for the top prediction.
        all_probs: Dictionary mapping each emotion to its probability.
        image_path: Original image path (for display).
    """
    print("=" * 50)
    print("  PREDICTION RESULT")
    print("=" * 50)
    print(f"  Image:     {image_path}")
    print(f"  Predicted: {predicted_label.upper()}")
    print(f"  Confidence: {confidence * 100:.2f}%")
    print("-" * 50)
    print("  All probabilities:")
    for emotion, prob in all_probs.items():
        bar = "#" * int(prob * 30)
        marker = " <--" if emotion == predicted_label else ""
        print(f"    {emotion:>10s}: {prob * 100:6.2f}% {bar}{marker}")
    print("=" * 50)
