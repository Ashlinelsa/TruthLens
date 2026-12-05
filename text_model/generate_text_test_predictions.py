
import csv
import warnings
from pathlib import Path

import joblib
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Hide only the version warning for cleaner output.
# This does not resolve the underlying compatibility issue.
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "text_model" / "truthlens_text_combined_model.joblib"
TEXT_PATH = ROOT / "text_model" / "truthlens_cleaned_text.csv"
VISUAL_PATH = ROOT / "reports" / "visual_test_predictions_stratified_v2.csv"

OUTPUT_PATH = ROOT / "reports" / "text_test_predictions.csv"
REPORT_PATH = ROOT / "reports" / "text_test_inference_report.txt"


def main():
    print("=" * 60)
    print("TruthLens AI - Text Test Inference")
    print("=" * 60)

    print("Scikit-learn version:", sklearn.__version__)

    model = joblib.load(MODEL_PATH)

    with open(TEXT_PATH, "r", encoding="utf-8-sig", newline="") as f:
        text_rows = list(csv.DictReader(f))

    with open(VISUAL_PATH, "r", encoding="utf-8-sig", newline="") as f:
        visual_rows = list(csv.DictReader(f))

    text_by_id = {row["video_id"]: row for row in text_rows}

    results = []

    for visual in visual_rows:
        video_id = visual["video_id"]

        if video_id not in text_by_id:
            raise ValueError(f"Transcript missing for: {video_id}")

        text_row = text_by_id[video_id]

        if text_row["split"].strip().lower() != "test":
            raise ValueError(
                f"Data leakage check failed: {video_id} "
                f"belongs to {text_row['split']} split"
            )

        transcript = text_row["clean_transcript"].strip()

        if not transcript:
            raise ValueError(f"Empty transcript: {video_id}")

        probabilities = model.predict_proba([transcript])[0]
        prediction = int(model.predict([transcript])[0])

        results.append({
            "video_id": video_id,
            "actual_label": int(text_row["label"]),
            "predicted_label": prediction,
            "real_probability": float(probabilities[0]),
            "fake_probability": float(probabilities[1])
        })

    y_true = [r["actual_label"] for r in results]
    y_pred = [r["predicted_label"] for r in results]

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video_id",
                "actual_label",
                "predicted_label",
                "real_probability",
                "fake_probability"
            ]
        )
        writer.writeheader()
        writer.writerows(results)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0
    )

    report_text = f"""
TruthLens AI - Text Test Inference Report

Test videos: {len(results)}
Real videos: {y_true.count(0)}
Fake videos: {y_true.count(1)}

Accuracy:  {accuracy:.4f}
Precision: {precision:.4f}
Recall:    {recall:.4f}
F1-score:  {f1:.4f}

Confusion Matrix:
{cm}

Classification Report:
{report}

Predictions CSV: {OUTPUT_PATH}
"""

    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)
    print("TEXT PREDICTIONS SAVED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
