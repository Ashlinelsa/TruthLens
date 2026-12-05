
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from audio_model.audio_classifier import TruthLensAudioClassifier

DEVICE = torch.device("cpu")

TEST_DIR = (
    PROJECT_DIR / "datasets" / "deepfake-video-9.6k"
    / "processed" / "audio" / "test"
)

MODEL_PATH = PROJECT_DIR / "audio_model" / "best_audio_model.pth"
OUTPUT_CSV = PROJECT_DIR / "reports" / "audio_test_predictions.csv"
OUTPUT_REPORT = PROJECT_DIR / "reports" / "audio_test_inference_report.txt"


def main():

    print("=" * 55)
    print("TRUTHLENS AI - AUDIO TEST INFERENCE")
    print("=" * 55)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = TruthLensAudioClassifier().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    results = []
    y_true = []
    y_pred = []

    for class_name, label in [("real", 0), ("fake", 1)]:

        class_dir = TEST_DIR / class_name

        for feature_path in sorted(class_dir.glob("*.pt")):

            features = torch.load(
                feature_path,
                map_location="cpu",
                weights_only=True
            ).float()

            if tuple(features.shape) != (1, 128, 128):
                raise ValueError(
                    f"Unexpected shape in {feature_path}: "
                    f"{tuple(features.shape)}"
                )

            # Use the exact stored training features.
            inputs = features.unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                logits = model(inputs)
                probabilities = F.softmax(logits, dim=1)[0]

            prediction = int(torch.argmax(probabilities).item())
            real_probability = float(probabilities[0].item())
            fake_probability = float(probabilities[1].item())

            y_true.append(label)
            y_pred.append(prediction)

            results.append({
                "video_id": feature_path.stem,
                "actual_label": label,
                "predicted_label": prediction,
                "real_probability": real_probability,
                "fake_probability": fake_probability
            })

            print(
                f"{feature_path.stem}: "
                f"Fake probability = {fake_probability:.4f}"
            )

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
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

    report = (
        "TRUTHLENS AI - AUDIO TEST INFERENCE\n"
        "===================================\n"
        f"Test samples: {len(results)}\n"
        f"Real samples: {y_true.count(0)}\n"
        f"Fake samples: {y_true.count(1)}\n\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall: {recall:.4f}\n"
        f"F1-score: {f1:.4f}\n\n"
        f"Confusion matrix:\n{matrix}\n\n"
        f"Predictions CSV: {OUTPUT_CSV}\n"
    )

    OUTPUT_REPORT.write_text(report, encoding="utf-8")

    print("\n" + report)
    print("Saved:", OUTPUT_CSV)
    print("Saved:", OUTPUT_REPORT)


if __name__ == "__main__":
    main()
