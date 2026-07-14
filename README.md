# Facial Emotion Recognition using a Convolutional Neural Network (CNN)

A lightweight, reproducible project for classifying seven facial emotions from the FER2013 dataset using a simple CNN built with TensorFlow/Keras.

---

## Project Description

This project implements a Convolutional Neural Network (CNN) to classify facial expressions into seven basic emotions: **angry, disgust, fear, happy, sad, surprise,** and **neutral**. It is designed for a Master's research methodology course, prioritising simplicity, reproducibility, and scientific experimentation.

The model processes 48x48 grayscale face images and outputs a probability distribution over the seven emotion classes.

---

## Folder Structure

```
emotion_cnn/
│
├── dataset/                  # FER2013 dataset (train/validation/test splits)
│   ├── train/
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── sad/
│   │   ├── surprise/
│   │   └── neutral/
│   ├── validation/
│   │   └── ...
│   └── test/
│       └── ...
│
├── models/                   # Saved model weights
│   └── best_model.keras
│
├── logs/                     # Training logs
│   └── training_history.csv
│
├── results/                  # Evaluation results
│   ├── evaluation_metrics.csv
│   ├── classification_report.txt
│   ├── training_summary.txt
│   └── retest_results.csv
│
├── figures/                  # Generated figures
│   ├── accuracy.png
│   ├── loss.png
│   ├── training_curves.png
│   └── confusion_matrix.png
│
├── notebooks/                # Jupyter notebooks (optional)
│
├── src/                      # Source code modules
│   ├── __init__.py
│   ├── config.py             # Configuration dataclass
│   ├── data_loader.py        # Dataset loading utilities
│   ├── preprocessing.py      # Preprocessing & augmentation
│   ├── model.py              # CNN architecture definition
│   ├── train.py              # Training pipeline
│   ├── evaluate.py           # Evaluation & metrics
│   ├── predict.py            # Single-image prediction
│   ├── visualize.py          # Figure generation
│   └── utils.py              # Helper functions
│
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── run_train.py              # Train the model
├── run_evaluate.py           # Evaluate the trained model
├── run_predict.py            # Predict emotion in a single image
└── run_multiple_experiments.py  # Reproducibility experiments
```

---

## Installation

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it:

- **Windows:**
  ```bash
  venv\Scripts\activate
  ```

- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset Preparation

### FER2013 Dataset

Download the FER2013 dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) or [Challenges in Representation Learning](https:// challenges.research.google.com/data/3602).

### Expected Directory Structure

Organise the dataset as follows (split into train/validation/test):

```
dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   └── neutral/
├── validation/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   └── neutral/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── sad/
    ├── surprise/
    └── neutral/
```

Place the dataset folder inside the `emotion_cnn/` project directory so that `dataset/train/` is accessible relative to the project root.

---

## Training

Train the CNN model:

```bash
python run_train.py
```

This will:

- Load the training and validation datasets
- Apply data augmentation (horizontal flip, rotation, zoom, shift)
- Build and compile the CNN
- Train for up to 20 epochs with early stopping
- Save the best model to `models/best_model.keras`
- Save training history to `logs/training_history.csv`
- Generate accuracy and loss plots in `figures/`
- Save training summary to `results/training_summary.txt`

### Configuration

Modify hyperparameters in `src/config.py` before training:

```python
class Config:
    RANDOM_SEED = 42
    IMAGE_SIZE = 48
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 0.001
    # ... see config.py for all options
```

Or override at runtime:

```python
from src.config import get_config
config = get_config(RANDOM_SEED=123, EPOCHS=10)
```

---

## Evaluation

Evaluate the trained model on the test set:

```bash
python run_evaluate.py
```

This will:

- Load the saved model from `models/best_model.keras`
- Run predictions on the test set
- Print and save:
  - **Accuracy**
  - **Precision** (weighted and macro)
  - **Recall** (weighted and macro)
  - **F1-score** (weighted and macro)
  - **Classification report** (`results/classification_report.txt`)
  - **Confusion matrix** (`figures/confusion_matrix.png`)
  - **Metrics CSV** (`results/evaluation_metrics.csv`)

---

## Prediction

Predict the emotion in a single image:

```bash
python run_predict.py path/to/image.jpg
```

Example output:

```
==================================================
  PREDICTION RESULT
==================================================
  Image:     path/to/image.jpg
  Predicted: HAPPY
  Confidence: 94.32%
--------------------------------------------------
  All probabilities:
        angry:   1.23%
       disgust:  0.15%
         fear:   2.10%
         happy: 94.32% <--
          sad:   1.05%
     surprise:   0.80%
       neutral:  0.35%
==================================================
```

---

## Reproducibility Experiments

Run the model across multiple random seeds to verify reproducibility:

```bash
python run_multiple_experiments.py
```

This will:

- Train and evaluate the model with seeds: **42, 123, 2026**
- Collect accuracy, precision, recall, and F1 for each seed
- Compute **mean**, **standard deviation**, and **95% confidence interval**
- Save results to `results/retest_results.csv`

---

## Generated Figures

All figures are automatically saved to the `figures/` directory:

| File                       | Description                           |
| -------------------------- | ------------------------------------- |
| `accuracy.png`             | Training vs validation accuracy curve |
| `loss.png`                 | Training vs validation loss curve     |
| `training_curves.png`      | Combined 2-panel figure               |
| `confusion_matrix.png`     | Confusion matrix heatmap              |

---

## Model Architecture

```
EmotionCNN (Sequential)
├── Input              (48, 48, 1)
├── Conv2D 32, 3x3     (ReLU, same padding)
├── MaxPool 2x2
├── Conv2D 64, 3x3     (ReLU, same padding)
├── MaxPool 2x2
├── Flatten
├── Dense 128          (ReLU)
├── Dropout 0.5
└── Dense 7            (Softmax)
```

**Total parameters:** ~200K (lightweight, CPU-friendly)

---

## Tech Stack

| Library          | Purpose                          |
| ---------------- | -------------------------------- |
| Python 3.11      | Programming language             |
| TensorFlow/Keras | Deep learning framework          |
| OpenCV           | Image loading and preprocessing  |
| NumPy            | Numerical computation            |
| Matplotlib       | Visualization and plotting       |
| Scikit-Learn     | Evaluation metrics               |
| Pandas           | Data handling (CSV)              |

---

## Notes

- The project runs on **CPU** and does not require a GPU.
- Data augmentation is applied on-the-fly during training.
- Early stopping prevents overfitting by monitoring validation loss.
- All experiments are seeded for full reproducibility.
- No PyTorch dependency -- only TensorFlow/Keras.

---

## License

This project is for academic use (Master's research methodology course).
