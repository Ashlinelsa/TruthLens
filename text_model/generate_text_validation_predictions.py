
import csv
import warnings
from pathlib import Path

import joblib
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

# Hide only the version warning.
# This does not resolve the underlying compatibility issue.
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "text_model" / "truthlens_text_combined_model.joblib"
TEXT_PATH = ROOT / "text_model" / "truthlens_cleaned_text.csv"
VISUAL_PATH = ROOT / "reports" / "visual_validation_predictions_stratified_v2.csv"

OUTPUT_PATH = ROOT / "reports" / "text_validation_predictions.csv"


def main():
    print("=" * 60)
    print("TruthLens AI - Text Validation Inference")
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

        if text_row["split"].strip().lower() != "val":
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

    print("\nVALIDATION PREDICTIONS COMPLETED")
    print("Videos evaluated:", len(results))
    print("Real videos:", sum(r["actual_label"] == 0 for r in results))
    print("Fake videos:", sum(r["actual_label"] == 1 for r in results))
    print("Predictions saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
