
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "text_model" / "truthlens_cleaned_text.csv"
MODEL_PATH = ROOT / "text_model" / "truthlens_text_combined_model.joblib"
SPLIT_PATH = ROOT / "reports" / "dataset_split_stratified.csv"

OUTPUT_PATH = ROOT / "reports" / "text_test_predictions.csv"
REPORT_PATH = ROOT / "reports" / "text_test_report.txt"

print("=" * 55)
print("TruthLens AI - Text Model Test Evaluation")
print("=" * 55)

df = pd.read_csv(DATA_PATH)
split_df = pd.read_csv(SPLIT_PATH)

test_ids = split_df.loc[
    split_df["split"] == "test", "video_id"
].tolist()

test_df = df[df["video_id"].isin(test_ids)].copy()

if len(test_df) != 30:
    raise ValueError(
        f"Expected 30 test transcripts, found {len(test_df)}"
    )

if test_df["video_id"].nunique() != 30:
    raise ValueError("Duplicate or missing test video IDs found.")

model = joblib.load(MODEL_PATH)

X = test_df["clean_transcript"].fillna("")
y_true = test_df["label"].astype(int)

probabilities = model.predict_proba(X)

classes = list(model.classes_)
fake_index = classes.index(1)

fake_probability = probabilities[:, fake_index]
predictions = (fake_probability >= 0.5).astype(int)

results = pd.DataFrame({
    "video_id": test_df["video_id"].values,
    "actual_label": y_true.values,
    "predicted_label": predictions,
    "real_probability": 1 - fake_probability,
    "fake_probability": fake_probability
})

results.to_csv(OUTPUT_PATH, index=False)

accuracy = accuracy_score(y_true, predictions)
precision = precision_score(y_true, predictions, zero_division=0)
recall = recall_score(y_true, predictions, zero_division=0)
f1 = f1_score(y_true, predictions, zero_division=0)
cm = confusion_matrix(y_true, predictions, labels=[0, 1])

report = classification_report(
    y_true,
    predictions,
    labels=[0, 1],
    target_names=["Real", "Fake"],
    zero_division=0
)

summary = f"""
TruthLens AI - Text Model Test Evaluation

Test videos: {len(test_df)}
Real videos: {(y_true == 0).sum()}
Fake videos: {(y_true == 1).sum()}

Accuracy:  {accuracy:.4f}
Precision: {precision:.4f}
Recall:    {recall:.4f}
F1-score:  {f1:.4f}

Confusion Matrix:
{cm}

Classification Report:
{report}
"""

print(summary)

REPORT_PATH.write_text(summary, encoding="utf-8")

print("Predictions saved:", OUTPUT_PATH)
print("Report saved:", REPORT_PATH)
print("Text test evaluation completed.")
