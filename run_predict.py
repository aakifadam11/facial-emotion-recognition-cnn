"""
Entry point for predicting the emotion in a single image.

Usage:
    python run_predict.py path/to/image.jpg
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import get_config
from src.predict import predict_emotion, print_prediction


def main() -> None:
    """Parse CLI arguments and run prediction."""
    if len(sys.argv) < 2:
        print("Usage: python run_predict.py <image_path>")
        print("Example: python run_predict.py dataset/test/happy/face_001.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.isfile(image_path):
        print(f"[ERROR] File not found: {image_path}")
        sys.exit(1)

    config = get_config()

    predicted_label, confidence, all_probs = predict_emotion(image_path, config)
    print_prediction(predicted_label, confidence, all_probs, image_path)


if __name__ == "__main__":
    main()
