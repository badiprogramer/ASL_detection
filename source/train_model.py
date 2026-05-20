import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.ensemble import RandomForestClassifier

import torch
import torch.nn as nn
import torch.optim as optim

import seaborn as sns


from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))



# =========================
# WCZYTANIE DANYCH
# =========================

from config import CSV_PATH, RESULTS_DIR
import os
import json

df = pd.read_csv(CSV_PATH)

dataset_stats = {
    "total_samples": len(df),
    "samples_per_class": df["label"].value_counts().to_dict(),
    "class_percentages": (df["label"].value_counts(normalize=True) * 100).round(2).to_dict()
}

with open(os.path.join(RESULTS_DIR, "dataset_stats.json"), "w") as f:
    json.dump(dataset_stats, f, indent=4)

# Features = wszystkie kolumny poza label
X = df.drop("label", axis=1).values

# Labels = litery
y = df["label"].values


# =========================
# ENCODE LABELI
# =========================

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("Klasy:")
print(label_encoder.classes_)


# =========================
# PODZIAŁ TRAIN / TEST
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)


# =========================
# NORMALIZACJA
# =========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# =========================
# RANDOM FOREST
# =========================

print("\n========== RANDOM FOREST ==========")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_predictions)
rf_report = classification_report(
    y_test,
    rf_predictions,
    target_names=label_encoder.classes_,
    output_dict=True
)

with open(os.path.join(RESULTS_DIR, "random_forest_report.json"), "w") as f:
    json.dump(rf_report, f, indent=4)

print(f"Accuracy: {rf_accuracy:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        rf_predictions,
        target_names=label_encoder.classes_
    )
)


# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_test, rf_predictions)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Random Forest Confusion Matrix")

plt.savefig(os.path.join(RESULTS_DIR, "random_forest_confusion_matrix.png"))
plt.show()


# =========================
# PYTORCH MLP
# =========================

print("\n========== MLP ==========")

# Zamiana numpy -> torch tensor
X_train_tensor = torch.FloatTensor(X_train)
X_test_tensor = torch.FloatTensor(X_test)

y_train_tensor = torch.LongTensor(y_train)
y_test_tensor = torch.LongTensor(y_test)


# =========================
# MODEL
# =========================

class MLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)


model = MLP(
    input_size=X_train.shape[1],
    num_classes=len(label_encoder.classes_)
)


# =========================
# LOSS + OPTIMIZER
# =========================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# =========================
# TRENING
# =========================

epochs = 100

loss_history = []

for epoch in range(epochs):

    # Forward
    outputs = model(X_train_tensor)

    loss = criterion(outputs, y_train_tensor)

    # Backward
    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")


# =========================
# WYKRES LOSS
# =========================

plt.figure(figsize=(8, 5))

plt.plot(loss_history)

plt.title("MLP Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.savefig(os.path.join(RESULTS_DIR, "mlp_loss_curve.png"))
plt.show()


# =========================
# TEST MLP
# =========================

with torch.no_grad():

    test_outputs = model(X_test_tensor)

    _, predicted = torch.max(test_outputs, 1)

mlp_accuracy = accuracy_score(
    y_test,
    predicted.numpy()
)

mlp_report = classification_report(
    y_test,
    predicted.numpy(),
    target_names=label_encoder.classes_,
    output_dict=True
)

with open(os.path.join(RESULTS_DIR, "mlp_report.json"), "w") as f:
    json.dump(mlp_report, f, indent=4)

print(f"\nMLP Accuracy: {mlp_accuracy:.4f}")

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predicted.numpy(),
        target_names=label_encoder.classes_
    )
)


# =========================
# CONFUSION MATRIX MLP
# =========================

cm = confusion_matrix(
    y_test,
    predicted.numpy()
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("MLP Confusion Matrix")

plt.savefig(os.path.join(RESULTS_DIR, "mlp_confusion_matrix.png"))
plt.show()


# save modelini

from config import MODELS_DIR
import joblib

joblib.dump(rf_model, MODELS_DIR / "rf_model.pkl")
joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
joblib.dump(label_encoder, MODELS_DIR / "label_encoder.pkl")

print("\nModel zapisany.")