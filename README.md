Comments made with AI.

# ASL Hand Gesture Recognition using MediaPipe and Machine Learning

This project focuses on real-time recognition of static ASL (American Sign Language) hand gestures using a webcam, MediaPipe hand tracking and machine learning models.

The application detects a hand from a webcam feed, extracts 21 hand landmarks and predicts the shown ASL letter in real time.

---

# Supported Letters

The current version supports the following ASL letters:

```text
A B C F I L M O P U V W Y
```

The dataset was collected manually using a webcam.

---

# How the Program Works

The complete prediction pipeline:

```text
Webcam
↓
MediaPipe hand detection
↓
21 hand landmarks
↓
Feature normalization
↓
Machine Learning model
↓
Predicted ASL letter
```

---

# Hand Landmark Detection

The project uses MediaPipe Hands to detect hand landmarks.

MediaPipe extracts 21 characteristic points of the hand:
- fingertips,
- finger joints,
- wrist position.

Each point contains:
- x coordinate,
- y coordinate.

Instead of using raw images, the model works only on numerical hand landmark coordinates.

This significantly simplifies the classification problem.

---

# Feature Extraction and Normalization

Each hand gesture is converted into a numerical feature vector:

```text
[x0, y0, x1, y1, ..., x20, y20]
```

This creates:

```text
42 numerical features
```

To improve robustness, all landmarks are normalized relative to the wrist position.

This makes the model less sensitive to:
- hand position on screen,
- camera movement,
- small translation changes,
- distance from camera.

Without normalization, the model performed significantly worse when the hand was moved further from the webcam.

---

# Machine Learning Models

Two models were tested:

## 1. Random Forest

Classical machine learning classifier from scikit-learn.

## 2. PyTorch MLP

A simple neural network with:
- fully connected layers,
- ReLU activation,
- CrossEntropyLoss,
- Adam optimizer.

The final real-time application uses the Random Forest model because it achieved better accuracy.

---

# Project Structure

```text
ASL_DETECTION/
│
├── data/                  # CSV dataset
├── debug_images/          # Saved debug gesture images
├── models/                # Saved trained models
├── results/               # Confusion matrices, reports, plots
├── screenshots/           # Screenshots used in README
├── source/                # Main source code
├── source_helper/         # Helper scripts
│
├── config.py
├── demo_camera.py         # Real-time webcam detection
├── requirements.txt
└── README.md
```

---

# Dataset Collection

The project contains a custom dataset collection script.

Workflow:

1. Show ASL gesture to webcam
2. Press corresponding keyboard letter
3. Save landmarks to CSV
4. Save debug image

Each sample contains:

```text
42 normalized landmark values + label
```

Debug images are automatically saved with:
- detected hand,
- landmark visualization,
- MediaPipe connections.

---

# Real-Time Webcam Prediction

### Letter A

![Prediction A](screenshots/A.png)

---

### Letter U

![Prediction C](screenshots/U.png)

---

### Letter V

![Prediction L](screenshots/V.png)

---

### Letter Y

![Prediction V](screenshots/Y.png)

---

### Letter U from a phone

![Prediction Y](screenshots/U_phone.png)

---


# Training Setup

Dataset split:

```text
80% training
20% testing
```

Preprocessing steps:
- label encoding,
- feature standardization,
- train/test split with stratification.

---

# Results

# Random Forest Results

Accuracy:

```text
99.81%
```

Classification summary:

| Metric | Value |
|---|---|
| Accuracy | 0.9981 |
| Macro Avg F1 | 1.00 |
| Weighted Avg F1 | 1.00 |

The Random Forest classifier achieved almost perfect performance.

Only one noticeable confusion appeared:

```text
V → U
```

This happened because both gestures contain very similar finger configurations.

The model was able to correctly distinguish difficult gestures such as:
- M,
- O,
- P,
- W,
- Y.

The very high performance is mainly caused by:
- clean landmark-based features,
- relatively small number of classes,
- consistent dataset conditions,
- MediaPipe feature extraction.

---

# MLP Results

Accuracy:

```text
78.75%
```

Classification summary:

| Metric | Value |
|---|---|
| Accuracy | 0.7875 |
| Macro Avg F1 | 0.72 |
| Weighted Avg F1 | 0.75 |

The neural network achieved significantly worse results compared to Random Forest.

The loss curve shows stable learning progress:

```text
2.58 → 0.88
```

---

# Analysis of Incorrect Predictions

The MLP model struggled mainly with visually similar gestures.

## A ↔ Y

Both gestures contain:
- folded fingers,
- compact hand shape,
- similar thumb positioning.

This caused the neural network to confuse them frequently.

---

## C ↔ O

Both letters form rounded hand shapes.

The landmark geometry becomes very similar, especially when the hand is slightly rotated.

---

## U ↔ V ↔ W

These gestures differ mostly by:
- number of extended fingers,
- spacing between fingers.

Small variations in hand position or finger distance caused prediction errors.

---

## Why Random Forest Worked Better

The project uses:

```text
42 structured numerical features
```

instead of raw images.

Random Forest models usually perform very well on:
- small datasets,
- tabular data,
- structured numerical features.

The MLP neural network would likely improve with:
- larger dataset,
- more users,
- data augmentation,
- dropout,
- deeper architecture.

---

# Real-Time Webcam Inference

The final application performs gesture recognition in real time.

The application displays:
- predicted letter,
- confidence score,
- FPS counter.

Typical performance:

```text
~30 FPS
```

The final real-time application uses the Random Forest classifier.

---

# Installation

Install required libraries:

```bash
pip install -r requirements.txt
```

---

# Usage

## Collect Dataset

```bash
python collect_data.py
```

## Train Models

```bash
python train_model.py
```

## Run Real-Time Detection

```bash
python demo_camera.py
```

---

# Future Improvements

Possible future improvements:
- adding full ASL alphabet,
- improving rotation robustness,
- collecting data from multiple users,
- dynamic gesture recognition,
- CNN-based image classification,
- better dataset balancing.

---

# Conclusion

This project demonstrates a complete real-time machine learning pipeline for ASL hand gesture recognition.

The combination of MediaPipe hand landmarks and Random Forest classification achieved very high accuracy while remaining lightweight and fast enough