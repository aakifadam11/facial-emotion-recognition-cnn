"""
Utility functions for seeding, timing, logging, and file management.

Provides deterministic behaviour across runs and helpers used by
other modules in the pipeline.
"""

import os
import csv
import random
import time
from typing import Dict, Any, List

import numpy as np
import tensorflow as tf


def set_seeds(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Integer seed value applied to Python, NumPy, and TensorFlow.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.random.set_seed(seed)


def start_timer() -> float:
    """
    Return the current wall-clock time (seconds).

    Returns:
        Timestamp from time.time().
    """
    return time.time()


def stop_timer(start: float) -> float:
    """
    Compute elapsed seconds since *start*.

    Args:
        start: Timestamp returned by start_timer().

    Returns:
        Elapsed time in seconds, rounded to 2 decimals.
    """
    return round(time.time() - start, 2)


def format_time(seconds: float) -> str:
    """Convert seconds to a human-readable string HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def save_dict_to_csv(data: Dict[str, Any], filepath: str) -> None:
    """
    Write a flat dictionary to a single-row CSV file.

    Args:
        data: Key-value pairs to store.
        filepath: Destination CSV file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        writer.writeheader()
        writer.writerow(data)


def append_row_to_csv(row: Dict[str, Any], filepath: str) -> None:
    """
    Append a row to a CSV file, creating it with headers if needed.

    Args:
        row: Key-value pairs to append.
        filepath: Destination CSV file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def read_csv_as_dicts(filepath: str) -> List[Dict[str, str]]:
    """
    Read a CSV file and return a list of row dictionaries.

    Args:
        filepath: Path to the CSV file.

    Returns:
        List of OrderedDicts, one per row.
    """
    rows: List[Dict[str, str]] = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def count_images_per_class(directory: str, class_names: List[str]) -> Dict[str, int]:
    """
    Count the number of image files in each class sub-directory.

    Args:
        directory: Root directory containing class folders.
        class_names: List of class folder names.

    Returns:
        Dictionary mapping class name to image count.
    """
    counts: Dict[str, int] = {}
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}
    for cls in class_names:
        cls_path = os.path.join(directory, cls)
        if os.path.isdir(cls_path):
            counts[cls] = sum(
                1 for f in os.listdir(cls_path)
                if os.path.splitext(f)[1].lower() in image_extensions
            )
        else:
            counts[cls] = 0
    return counts
