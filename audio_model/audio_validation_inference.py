
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from audio_model.audio_classifier import TruthLensAudioClassifier

DEVICE = torch.device("cpu")

VAL_DIR = (
    PROJECT_DIR / "datasets" / "deepfake-video-9.6k"
    / "processed" / "audio" / "val"
)

MODEL_PATH = PROJECT_DIR / "audio_model" / "best_audio_model.pth"
VISUAL_PATH = (
    PROJECT_DIR / "reports"
    / "visual_validation_predictions_stratified_v2.csv"
)
OUTPUT_CSV = PROJECT_DIR / "reports" / "audio_validation_predictions.csv"


def main():
    print("=" * 60)
    print("TruthLens AI - Audio Validation Inference")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not VISUAL_PATH.exists():
        raise FileNotFoundError(f"Visual validation file not found: {VISUAL_PATH}")

    model = TruthLensAudioClassifier().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    with open(VISUAL_PATH, "r", encoding="utf-8-sig", newline="") as f:
        visual_rows = list(csv.DictReader(f))

    expected = {
        row["video_id"]: int(row["actual_label"])
        for row in visual_rows
    }

    results = []

    for class_name, label in [("real", 0), ("fake", 1)]:
        class_dir = VAL_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(f"Missing folder: {class_dir}")

        for feature_path in sorted(class_dir.glob("*.pt")):
            video_id = feature_path.stem

            if video_id not in expected:
                raise ValueError(
                    f"Audio feature is not in current validation split: {video_id}"
                )

            if expected[video_id] != label:
                raise ValueError(
                    f"Label mismatch for {video_id}: "
                    f"audio={label}, visual={expected[video_id]}"
                )

            features = torch.load(
                feature_path,
                map_location="cpu",
                weights_only=True
            ).float()

            if tuple(features.shape) != (1, 128, 128):
                raise ValueError(
                    f"Unexpected feature shape in {feature_path}: "
                    f"{tuple(features.shape)}"
                )

            inputs = features.unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                logits = model(inputs)
                probabilities = F.softmax(logits, dim=1)[0]

            prediction = int(torch.argmax(probabilities).item())

            results.append({
                "video_id": video_id,
                "actual_label": label,
                "predicted_label": prediction,
                "real_probability": float(probabilities[0].item()),
                "fake_probability": float(probabilities[1].item())
            })

    results.sort(key=lambda row: row["video_id"])

    result_ids = {row["video_id"] for row in results}

    if result_ids != set(expected):
        missing = sorted(set(expected) - result_ids)
        extra = sorted(result_ids - set(expected))
        raise ValueError(
            f"Audio validation alignment failed. "
            f"Missing: {missing}; Extra: {extra}"
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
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

    print("\nAUDIO VALIDATION COMPLETED")
    print("Videos evaluated:", len(results))
    print("Real videos:", sum(r["actual_label"] == 0 for r in results))
    print("Fake videos:", sum(r["actual_label"] == 1 for r in results))
    print("Predictions saved to:")
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
