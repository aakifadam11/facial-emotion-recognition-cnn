"""
Entry point for evaluating a trained model.

Usage:
    python run_evaluate.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import get_config
from src.evaluate import evaluate


def main() -> None:
    """Run the full evaluation pipeline."""
    config = get_config()
    metrics = evaluate(config)

    print("\n[INFO] Evaluation pipeline completed successfully.")


if __name__ == "__main__":
    main()
