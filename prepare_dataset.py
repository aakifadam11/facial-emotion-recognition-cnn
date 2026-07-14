"""
Download and prepare the FER2013 dataset.

Downloads via the Kaggle API, then splits the training set into
train (80%) and validation (20%) if no validation folder exists.

Setup:
    pip install kaggle
    Place kaggle.json in ~/.kaggle/ (Windows: C:\\Users\\<user>\\.kaggle\\)
    Get API key from: https://www.kaggle.com/settings

Usage:
    python prepare_dataset.py
"""

import os
import csv
import shutil
import subprocess
import sys
import random
import numpy as np
from PIL import Image

OUTPUT_DIR = "dataset"
KAGGLE_DATASET = "msambare/fer2013"

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

USAGE_MAP = {
    "Training": "train",
    "PublicTest": "validation",
    "PrivateTest": "test",
}

IMAGE_SIZE = 48
VALIDATION_RATIO = 0.2


def count_images_in_split(split: str) -> int:
    """Count total images in a split folder."""
    total = 0
    for emotion in EMOTIONS:
        folder = os.path.join(OUTPUT_DIR, split, emotion)
        if os.path.isdir(folder):
            total += len([f for f in os.listdir(folder)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    return total


def dataset_ready() -> bool:
    """Check if all three splits exist with images."""
    for split in ["train", "validation", "test"]:
        if count_images_in_split(split) == 0:
            return False
    return True


def print_summary() -> None:
    """Print dataset summary."""
    print("\n[INFO] Dataset summary:")
    print("-" * 50)
    total = 0
    for split in ["train", "validation", "test"]:
        cnt = count_images_in_split(split)
        total += cnt
        print(f"  {split:>10s}: {cnt:>5d} images")
    print("-" * 50)
    print(f"  {'TOTAL':>10s}: {total:>5d}")
    print("-" * 50)


def download_dataset() -> None:
    """Download the FER2013 dataset via Kaggle."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("[INFO] Downloading FER2013 via Kaggle ...")

    # Try Kaggle CLI
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
             "-p", OUTPUT_DIR, "--unzip"],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode == 0:
            print("[INFO] Download complete.")
            return
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Try Kaggle Python API
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(KAGGLE_DATASET, path=OUTPUT_DIR, unzip=True)
        print("[INFO] Download complete.")
        return
    except Exception:
        pass

    # CSV fallback
    csv_path = os.path.join(OUTPUT_DIR, "fer2013.csv")
    if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 100000:
        print("[INFO] Found fer2013.csv, converting to images ...")
        csv_to_images(csv_path)
        return

    print("\n[ERROR] Download failed. Please manually download from:")
    print("  https://www.kaggle.com/datasets/msambare/fer2013")
    print(f"  Extract into: {os.path.abspath(OUTPUT_DIR)}")
    sys.exit(1)


def csv_to_images(csv_path: str) -> None:
    """Convert FER2013 CSV to image folders."""
    counts = {s: {e: 0 for e in EMOTIONS} for s in USAGE_MAP.values()}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row_idx, row in enumerate(reader):
            if len(row) < 3:
                continue
            try:
                emotion_label = int(row[0])
            except ValueError:
                continue
            if emotion_label not in range(7):
                continue
            usage = row[2].strip()
            if usage not in USAGE_MAP:
                continue
            try:
                pixels = np.array([int(p) for p in row[1].strip().split()], dtype=np.uint8)
            except ValueError:
                continue
            if pixels.size != IMAGE_SIZE * IMAGE_SIZE:
                continue

            img = Image.fromarray(pixels.reshape(IMAGE_SIZE, IMAGE_SIZE), mode="L")
            split = USAGE_MAP[usage]
            emotion = EMOTIONS[emotion_label]
            save_dir = os.path.join(OUTPUT_DIR, split, emotion)
            os.makedirs(save_dir, exist_ok=True)
            img.save(os.path.join(save_dir, f"img_{counts[split][emotion]:05d}.png"))
            counts[split][emotion] += 1
            if (row_idx + 1) % 5000 == 0:
                print(f"[INFO] Processed {row_idx + 1} rows ...")


def split_train_validation() -> None:
    """
    Split the training set into train (80%) and validation (20%).

    Moves 20% of each emotion's training images to the validation folder.
    """
    val_dir = os.path.join(OUTPUT_DIR, "validation")
    if count_images_in_split("validation") > 0:
        print("[INFO] Validation set already exists. Skipping split.")
        return

    print("[INFO] Splitting training data into train (80%) + validation (20%) ...")

    for emotion in EMOTIONS:
        train_emotion_dir = os.path.join(OUTPUT_DIR, "train", emotion)
        val_emotion_dir = os.path.join(val_dir, emotion)

        if not os.path.isdir(train_emotion_dir):
            print(f"[WARNING] {train_emotion_dir} not found, skipping.")
            continue

        os.makedirs(val_emotion_dir, exist_ok=True)

        images = sorted([f for f in os.listdir(train_emotion_dir)
                         if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        random.seed(42)
        random.shuffle(images)

        val_count = int(len(images) * VALIDATION_RATIO)
        val_images = images[:val_count]

        for img_name in val_images:
            src = os.path.join(train_emotion_dir, img_name)
            dst = os.path.join(val_emotion_dir, img_name)
            shutil.move(src, dst)

        print(f"  {emotion:>10s}: moved {val_count} images to validation")

    print("[INFO] Train/validation split complete.")


def main() -> None:
    """Run the full pipeline."""
    print("=" * 50)
    print("  FER2013 DATASET PREPARATION")
    print("=" * 50)

    if dataset_ready():
        print("[INFO] Dataset already fully prepared.")
        print_summary()
        print("\n[INFO] You can now run: python run_train.py")
        return

    # Download if train folder is empty
    if count_images_in_split("train") == 0:
        download_dataset()

    # Split into train + validation if needed
    if count_images_in_split("validation") == 0:
        split_train_validation()

    if dataset_ready():
        print_summary()
    else:
        print("[WARNING] Dataset may be incomplete. Check folder structure.")

    print("\n[INFO] You can now run: python run_train.py")


if __name__ == "__main__":
    main()
