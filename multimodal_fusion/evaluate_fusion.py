
from pathlib import Path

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
REPORTS = ROOT / "reports"

VISUAL_FILE = REPORTS / "visual_test_predictions_stratified_v2.csv"
AUDIO_FILE = REPORTS / "audio_test_predictions.csv"
TEXT_FILE = REPORTS / "text_test_predictions.csv"

OUTPUT_FILE = REPORTS / "multimodal_fusion_predictions.csv"
REPORT_FILE = REPORTS / "multimodal_fusion_report.txt"

print("=" * 60)
print("TruthLens AI - Multimodal Fusion Evaluation")
print("=" * 60)

# Load predictions
visual = pd.read_csv(VISUAL_FILE)
audio = pd.read_csv(AUDIO_FILE)
text = pd.read_csv(TEXT_FILE)

# Keep only required columns and rename probabilities
visual = visual[[
    "video_id", "actual_label", "fake_probability"
]].rename(columns={
    "fake_probability": "visual_fake_probability"
})

audio = audio[[
    "video_id", "actual_label", "fake_probability"
]].rename(columns={
    "actual_label": "audio_actual_label",
    "fake_probability": "audio_fake_probability"
})

text = text[[
    "video_id", "actual_label", "fake_probability"
]].rename(columns={
    "actual_label": "text_actual_label",
    "fake_probability": "text_fake_probability"
})

# Merge using video IDs
merged = visual.merge(audio, on="video_id", how="inner")
merged = merged.merge(text, on="video_id", how="inner")

# Verify all test videos are present
if len(merged) != 30 or merged["video_id"].nunique() != 30:
    raise ValueError(
        f"Expected 30 unique matching videos, found {len(merged)}"
    )

# Verify ground-truth labels agree
if not (
    (merged["actual_label"] == merged["audio_actual_label"]).all()
    and
    (merged["actual_label"] == merged["text_actual_label"]).all()
):
    raise ValueError("Actual labels do not match across modalities.")

print("\nAll three modalities successfully aligned.")
print("Common test videos:", len(merged))

# Equal-weight probability fusion
merged["fusion_fake_probability"] = (
    merged["visual_fake_probability"]
    + merged["audio_fake_probability"]
    + merged["text_fake_probability"]
) / 3

merged["fusion_real_probability"] = (
    1 - merged["fusion_fake_probability"]
)

merged["fusion_predicted_label"] = (
    merged["fusion_fake_probability"] >= 0.5
).astype(int)

# Identify agreement and disagreement
merged["modalities_agree"] = (
    (
        (merged["visual_fake_probability"] >= 0.5).astype(int)
        == (merged["audio_fake_probability"] >= 0.5).astype(int)
    )
    &
    (
        (merged["audio_fake_probability"] >= 0.5).astype(int)
        == (merged["text_fake_probability"] >= 0.5).astype(int)
    )
)

y_true = merged["actual_label"]
y_pred = merged["fusion_predicted_label"]

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Real", "Fake"],
    zero_division=0
)

# Save predictions
merged.to_csv(OUTPUT_FILE, index=False)

summary = f"""
TRUTHLENS AI - MULTIMODAL FUSION EVALUATION

Fusion method: Equal-weight probability averaging
Visual weight: 1/3
Audio weight: 1/3
Text weight: 1/3

Common test videos: {len(merged)}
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

Modalities agreeing on all three:
{merged['modalities_agree'].sum()} / {len(merged)}

Predictions saved to:
{OUTPUT_FILE}
"""

print(summary)
REPORT_FILE.write_text(summary, encoding="utf-8")

print("Fusion evaluation completed successfully.")
