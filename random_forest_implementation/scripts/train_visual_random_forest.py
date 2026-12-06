
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_FILE = BASE_DIR / "features" / "visual_features.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load visual features
df = pd.read_csv(FEATURE_FILE)

# Separate input features and labels
X = df.drop(columns=["video", "label"])
y = df["label"]

print("Visual dataset loaded")
print("Total samples:", len(df))
print("Feature count:", X.shape[1])

print("\nLabel distribution:")
print(y.value_counts())

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# Train model
print("\nTraining Visual Random Forest...")
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== VISUAL MODEL RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
report = classification_report(
    y_test,
    y_pred,
    target_names=["Real", "Fake"]
)
print(report)

print("\nConfusion Matrix:")
matrix = confusion_matrix(y_test, y_pred)
print(matrix)

# Save trained model
model_path = MODEL_DIR / "visual_random_forest.joblib"
joblib.dump(model, model_path)

# Save evaluation report
report_path = REPORT_DIR / "visual_random_forest_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("VISUAL RANDOM FOREST MODEL RESULTS\n\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))

print("\nModel saved:", model_path)
print("Report saved:", report_path)
print("\nVisual Random Forest training completed!")
