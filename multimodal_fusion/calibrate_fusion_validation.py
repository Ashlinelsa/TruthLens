
import csv
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

FILES = {
    "visual": REPORTS / "visual_validation_predictions_stratified_v2.csv",
    "audio": REPORTS / "audio_validation_predictions.csv",
    "text": REPORTS / "text_validation_predictions.csv"
}

OUTPUT_CSV = REPORTS / "fusion_validation_calibration.csv"
OUTPUT_REPORT = REPORTS / "fusion_validation_calibration_report.txt"

WEIGHT_CONFIGS = {
    "equal_weights": {
        "visual": 1 / 3,
        "audio": 1 / 3,
        "text": 1 / 3
    },
    "visual_text_emphasis": {
        "visual": 0.45,
        "audio": 0.10,
        "text": 0.45
    },
    "balanced_multimodal": {
        "visual": 0.40,
        "audio": 0.20,
        "text": 0.40
    }
}

THRESHOLDS = [0.45, 0.50, 0.55]


def load_predictions(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"No predictions found in {path}")

    return {row["video_id"]: row for row in rows}


def calculate_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "confusion_matrix": str(cm.tolist())
    }


def main():
    print("=" * 65)
    print("TRUTHLENS AI - VALIDATION FUSION CALIBRATION")
    print("=" * 65)

    predictions = {
        name: load_predictions(path)
        for name, path in FILES.items()
    }

    id_sets = {
        name: set(rows.keys())
        for name, rows in predictions.items()
    }

    if not (
        id_sets["visual"] ==
        id_sets["audio"] ==
        id_sets["text"]
    ):
        raise ValueError("Video IDs do not match across modalities.")

    video_ids = sorted(id_sets["visual"])

    if len(video_ids) != 30:
        raise ValueError(
            f"Expected 30 validation videos, found {len(video_ids)}."
        )

    y_true = []
    probabilities = {
        name: {} for name in FILES
    }

    individual_predictions = {
        name: {} for name in FILES
    }

    for video_id in video_ids:
        labels = {
            int(predictions[name][video_id]["actual_label"])
            for name in FILES
        }

        if len(labels) != 1:
            raise ValueError(
                f"Actual labels disagree for {video_id}"
            )

        actual = labels.pop()

        if actual not in (0, 1):
            raise ValueError(f"Invalid actual label: {actual}")

        y_true.append(actual)

        for name in FILES:
            row = predictions[name][video_id]
            probability = float(row["fake_probability"])

            if not 0 <= probability <= 1:
                raise ValueError(
                    f"Invalid {name} probability for {video_id}"
                )

            probabilities[name][video_id] = probability

            # Visual CSV has no predicted_label column.
            # Calculate it from its fake probability at 0.50.
            if "predicted_label" in row and row["predicted_label"] != "":
                predicted = int(row["predicted_label"])
            else:
                predicted = int(probability >= 0.50)

            individual_predictions[name][video_id] = predicted

    print(f"\nValidation videos: {len(video_ids)}")
    print(f"Real videos: {y_true.count(0)}")
    print(f"Fake videos: {y_true.count(1)}")

    print("\nINDIVIDUAL MODEL PERFORMANCE")
    print("-" * 65)

    individual_results = {}

    for name in FILES:
        y_pred = [
            individual_predictions[name][video_id]
            for video_id in video_ids
        ]

        metrics = calculate_metrics(y_true, y_pred)
        individual_results[name] = metrics

        print(
            f"{name.upper():8} "
            f"Accuracy={metrics['accuracy']:.4f} "
            f"Precision={metrics['precision']:.4f} "
            f"Recall={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f}"
        )

    results = []

    print("\nFUSION CONFIGURATION RESULTS")
    print("-" * 65)

    for config_name, weights in WEIGHT_CONFIGS.items():

        for threshold in THRESHOLDS:
            y_pred = []

            for video_id in video_ids:
                fused_probability = sum(
                    probabilities[name][video_id] * weights[name]
                    for name in weights
                ) / sum(weights.values())

                y_pred.append(
                    int(fused_probability >= threshold)
                )

            metrics = calculate_metrics(y_true, y_pred)

            result = {
                "configuration": config_name,
                "visual_weight": weights["visual"],
                "audio_weight": weights["audio"],
                "text_weight": weights["text"],
                "threshold": threshold,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "confusion_matrix": metrics["confusion_matrix"]
            }

            results.append(result)

            print(
                f"{config_name:23} "
                f"Threshold={threshold:.2f} "
                f"Accuracy={metrics['accuracy']:.4f} "
                f"Precision={metrics['precision']:.4f} "
                f"Recall={metrics['recall']:.4f} "
                f"F1={metrics['f1']:.4f}"
            )

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    report = [
        "TRUTHLENS AI - VALIDATION FUSION CALIBRATION",
        "=" * 60,
        "",
        f"Validation videos: {len(video_ids)}",
        f"Real videos: {y_true.count(0)}",
        f"Fake videos: {y_true.count(1)}",
        "",
        "INDIVIDUAL MODEL RESULTS"
    ]

    for name, metrics in individual_results.items():
        report.append(
            f"{name.upper()}: Accuracy={metrics['accuracy']:.4f}, "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}"
        )

    report.extend([
        "",
        "FUSION CONFIGURATIONS"
    ])

    for name, weights in WEIGHT_CONFIGS.items():
        report.append(
            f"{name}: Visual={weights['visual']:.4f}, "
            f"Audio={weights['audio']:.4f}, "
            f"Text={weights['text']:.4f}"
        )

    report.extend([
        "",
        "THRESHOLDS TESTED",
        str(THRESHOLDS),
        "",
        "FUSION RESULTS"
    ])

    for result in results:
        report.append(
            f"{result['configuration']} | "
            f"Threshold={result['threshold']:.2f} | "
            f"Accuracy={result['accuracy']:.4f} | "
            f"Precision={result['precision']:.4f} | "
            f"Recall={result['recall']:.4f} | "
            f"F1={result['f1']:.4f} | "
            f"CM={result['confusion_matrix']}"
        )

    report.extend([
        "",
        "METHODOLOGY NOTES",
        "1. Validation data only was used.",
        "2. Visual predictions were derived from fake probability",
        "   using a 0.50 threshold because its CSV lacks predicted_label.",
        "3. Fusion weights are predefined, not learned.",
        "4. The validation set contains only 30 videos.",
        "5. These comparisons may overfit the small validation set.",
        "6. Final test data must not be used to select weights.",
        "",
        f"CSV results: {OUTPUT_CSV}"
    ])

    OUTPUT_REPORT.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("VALIDATION CALIBRATION COMPLETED")
    print("=" * 65)
    print(f"CSV: {OUTPUT_CSV}")
    print(f"Report: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
