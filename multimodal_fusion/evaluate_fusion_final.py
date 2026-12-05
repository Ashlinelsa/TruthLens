
import csv
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

FILES = {
    "visual": REPORTS / "visual_test_predictions_stratified_v2.csv",
    "audio": REPORTS / "audio_test_predictions.csv",
    "text": REPORTS / "text_test_predictions.csv",
}

# Frozen using validation results only
WEIGHTS = {
    "visual": 1 / 3,
    "audio": 1 / 3,
    "text": 1 / 3,
}
THRESHOLD = 0.45


def load_predictions(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    required = {
        "video_id",
        "actual_label",
        "predicted_label",
        "fake_probability",
    }

    if not rows:
        raise ValueError(f"No prediction rows found: {path}")

    if not required.issubset(rows[0].keys()):
        raise ValueError(f"Missing required columns in {path}")

    return {row["video_id"]: row for row in rows}


def calculate_metrics(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=[0, 1]
        ),
    }


def main():
    print("=" * 65)
    print("TRUTHLENS AI - FINAL INDEPENDENT TEST EVALUATION")
    print("=" * 65)

    predictions = {
        name: load_predictions(path)
        for name, path in FILES.items()
    }

    video_ids = set(predictions["visual"])

    for name in ("audio", "text"):
        if set(predictions[name]) != video_ids:
            raise ValueError(
                f"Video IDs do not match for {name} predictions."
            )

    video_ids = sorted(video_ids)

    actual = []

    for video_id in video_ids:
        labels = {
            int(predictions[name][video_id]["actual_label"])
            for name in FILES
        }

        if len(labels) != 1:
            raise ValueError(
                f"Actual labels disagree for {video_id}"
            )

        actual.append(labels.pop())

    if set(actual) != {0, 1}:
        raise ValueError("Expected both Real (0) and Fake (1) labels.")

    individual_results = {}
    fake_probabilities = {}

    for name in FILES:
        individual_results[name] = []
        fake_probabilities[name] = []

        for video_id in video_ids:
            row = predictions[name][video_id]

            individual_results[name].append(
                int(row["predicted_label"])
            )

            probability = float(row["fake_probability"])

            if not 0 <= probability <= 1:
                raise ValueError(
                    f"Invalid probability for {name}: {video_id}"
                )

            fake_probabilities[name].append(probability)

    fused_probabilities = []
    fused_predictions = []

    for i in range(len(video_ids)):
        score = sum(
            WEIGHTS[name] * fake_probabilities[name][i]
            for name in FILES
        )

        fused_probabilities.append(score)
        fused_predictions.append(
            1 if score >= THRESHOLD else 0
        )

    results = {
        name: calculate_metrics(actual, individual_results[name])
        for name in FILES
    }

    results["fusion"] = calculate_metrics(
        actual, fused_predictions
    )

    report_lines = [
        "TRUTHLENS AI - FINAL INDEPENDENT TEST EVALUATION",
        "=" * 65,
        "",
        f"Test videos: {len(video_ids)}",
        f"Real videos: {actual.count(0)}",
        f"Fake videos: {actual.count(1)}",
        "",
        "FROZEN FUSION CONFIGURATION",
        "-" * 65,
        f"Visual weight: {WEIGHTS['visual']:.4f}",
        f"Audio weight:  {WEIGHTS['audio']:.4f}",
        f"Text weight:   {WEIGHTS['text']:.4f}",
        f"Threshold:     {THRESHOLD:.2f}",
        "",
        "MODEL PERFORMANCE",
        "-" * 65,
    ]

    for name in ("visual", "audio", "text", "fusion"):
        result = results[name]

        report_lines.extend([
            f"\n{name.upper()}",
            f"Accuracy:  {result['accuracy']:.4f}",
            f"Precision: {result['precision']:.4f}",
            f"Recall:    {result['recall']:.4f}",
            f"F1-score:  {result['f1']:.4f}",
            "Confusion matrix [[TN, FP], [FN, TP]]:",
            str(result["confusion_matrix"].tolist()),
        ])

    report_lines.extend([
        "",
        "FUSION CLASSIFICATION REPORT",
        "-" * 65,
        classification_report(
            actual,
            fused_predictions,
            labels=[0, 1],
            target_names=["Real", "Fake"],
            zero_division=0,
        ),
        "METHODOLOGY NOTES",
        "-" * 65,
        "1. Only the reserved test predictions were evaluated.",
        "2. Fusion weights were frozen using validation results.",
        "3. Fusion threshold was frozen at 0.45.",
        "4. Fusion combines the three fake probabilities.",
        "5. Individual predictions use each model's stored labels.",
        "6. Results describe this sampled dataset, not all social media videos.",
    ])

    report_text = "\n".join(report_lines)

    report_path = REPORTS / "final_test_evaluation_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    csv_path = REPORTS / "final_test_fusion_predictions.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "video_id",
            "actual_label",
            "visual_fake_probability",
            "audio_fake_probability",
            "text_fake_probability",
            "fused_fake_probability",
            "predicted_label",
        ])

        for i, video_id in enumerate(video_ids):
            writer.writerow([
                video_id,
                actual[i],
                fake_probabilities["visual"][i],
                fake_probabilities["audio"][i],
                fake_probabilities["text"][i],
                fused_probabilities[i],
                fused_predictions[i],
            ])

    print(report_text)
    print("\nReports saved:")
    print(report_path)
    print(csv_path)


if __name__ == "__main__":
    main()
