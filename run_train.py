"""
Entry point for training the emotion recognition CNN.

Usage:
    python run_train.py
"""

import sys
import os

# Ensure project root is on the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import get_config
from src.train import train
from src.visualize import generate_all_figures
from src.utils import start_timer, stop_timer, format_time


def main() -> None:
    """Run the full training pipeline."""
    config = get_config()
    total_timer = start_timer()

    model, summary = train(config)

    # Generate figures from the saved history CSV
    print("\n[INFO] Generating report figures ...")
    generate_all_figures(config)

    total_elapsed = stop_timer(total_timer)
    print(f"\n[INFO] Total pipeline time: {format_time(total_elapsed)}")
    print("[INFO] Training pipeline completed successfully.")


if __name__ == "__main__":
    main()
