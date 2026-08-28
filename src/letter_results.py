import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from tensorflow import keras
from tensorflow.keras import layers


# Load dataset
df = pd.read_csv("../datasets/batch12/letter-recognition.csv")

# Features and target
X = df.drop("letter", axis=1)
y = df["letter"]

# Encode target
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ANN model
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(26, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\n===== LETTER RECOGNITION ANN =====")
print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# Predictions
y_prob = model.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)

# Classification report
print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\n===== CONFUSION MATRIX =====")
print(cm)

# Save confusion matrix
import os
os.makedirs("../outputs/plots", exist_ok=True)

plt.figure(figsize=(10, 8))
plt.imshow(cm)
plt.title("Letter Recognition Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.tight_layout()
plt.savefig("../outputs/plots/letter_confusion_matrix.png")
plt.show()

# Save model
os.makedirs("../models", exist_ok=True)
model.save("../models/letter_ann.keras")

print("\nModel saved successfully.")