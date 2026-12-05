
import csv
import sys
from pathlib import Path

from torch.utils.data import DataLoader

# Add project root before importing project modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from visual_model.analyze_validation_threshold import (
    ValidationDataset,
    load_model,
    collect_predictions,
    BATCH_SIZE
)

REPORT_PATH = (
    PROJECT_ROOT / "reports" / "validation_video_predictions.csv"
)


def main():

    print("=" * 60)
    print("TruthLens AI - Validation Video Prediction Analysis")
    print("=" * 60)

    dataset = ValidationDataset()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nLoading trained model...")

    model = load_model()

    print("Model loaded successfully.")

    print("\nAnalyzing validation videos...")

    results = collect_predictions(model, loader)

    results.sort(
        key=lambda item: item["fake_probability"],
        reverse=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "video_id",
        "actual_label",
        "fake_probability",
        "predicted_at_020",
        "correct_at_020",
        "predicted_at_050",
        "correct_at_050",
        "frames"
    ]

    with open(
        REPORT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for item in results:

            actual = item["actual"]
            probability = item["fake_probability"]

            prediction_020 = (
                1 if probability >= 0.20 else 0
            )

            prediction_050 = (
                1 if probability >= 0.50 else 0
            )

            writer.writerow({
                "video_id": item["video_id"],
                "actual_label": (
                    "Fake" if actual == 1 else "Real"
                ),
                "fake_probability": round(probability, 4),
                "predicted_at_020": (
                    "Fake" if prediction_020 == 1 else "Real"
                ),
                "correct_at_020": (
                    prediction_020 == actual
                ),
                "predicted_at_050": (
                    "Fake" if prediction_050 == 1 else "Real"
                ),
                "correct_at_050": (
                    prediction_050 == actual
                ),
                "frames": item["frames"]
            })

    print("\nVIDEO-LEVEL PREDICTIONS")
    print("-" * 90)

    print(
        f"{'Video ID':<35}"
        f"{'Actual':<10}"
        f"{'Fake Prob.':<12}"
        f"{'At 0.20':<10}"
        f"{'At 0.50':<10}"
    )

    print("-" * 90)

    for item in results:

        actual = (
            "Fake" if item["actual"] == 1 else "Real"
        )

        probability = item["fake_probability"]

        prediction_020 = (
            "Fake" if probability >= 0.20 else "Real"
        )

        prediction_050 = (
            "Fake" if probability >= 0.50 else "Real"
        )

        print(
            f"{item['video_id'][:34]:<35}"
            f"{actual:<10}"
            f"{probability:<12.4f}"
            f"{prediction_020:<10}"
            f"{prediction_050:<10}"
        )

    print("\nTotal videos analyzed:", len(results))

    print("\nReport saved:")
    print(REPORT_PATH)

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
