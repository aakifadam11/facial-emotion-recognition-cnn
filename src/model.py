"""
CNN model definition.

Defines a simple Convolutional Neural Network for 7-class facial emotion
classification on 48x48 grayscale images.
"""

from tensorflow import keras
from tensorflow.keras import layers

from src.config import Config


def build_model(config: Config) -> keras.Model:
    """
    Build and compile the CNN model.

    Architecture:
        Input (48x48x1)
        -> Conv2D(32, 3x3, ReLU) -> MaxPool(2x2)
        -> Conv2D(64, 3x3, ReLU) -> MaxPool(2x2)
        -> Flatten
        -> Dense(128, ReLU) -> Dropout(0.5)
        -> Dense(7, Softmax)

    Args:
        config: Global Config instance providing image size and class count.

    Returns:
        A compiled keras.Model instance.
    """
    input_shape = (config.IMAGE_SIZE, config.IMAGE_SIZE, config.NUM_CHANNELS)

    model = keras.Sequential(
        [
            # --- Input ---
            layers.Input(shape=input_shape),

            # --- Block 1 ---
            layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                          name="conv1"),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool1"),

            # --- Block 2 ---
            layers.Conv2D(64, (3, 3), activation="relu", padding="same",
                          name="conv2"),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool2"),

            # --- Classifier head ---
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense1"),
            layers.Dropout(0.5, name="dropout"),
            layers.Dense(config.NUM_CLASSES, activation="softmax",
                         name="output"),
        ],
        name="EmotionCNN",
    )

    optimizer = keras.optimizers.Adam(learning_rate=config.LEARNING_RATE)

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def get_model_summary(config: Config) -> str:
    """
    Return the model summary as a string.

    Args:
        config: Global Config instance.

    Returns:
        Multi-line string with the Keras model summary.
    """
    model = build_model(config)
    lines: list = []
    model.summary(print_fn=lambda x: lines.append(x))
    return "\n".join(lines)
