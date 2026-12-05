
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "reports"

V1_REPORT = REPORT_DIR / "pretrained_visual_test_evaluation_stratified_threshold_030.txt"
V2_REPORT = REPORT_DIR / "pretrained_visual_test_evaluation_stratified_v2.txt"

OUTPUT_REPORT = REPORT_DIR / "visual_test_v1_v2_comparison.txt"


def extract_video_metrics(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"Report not found: {file_path}")

    content = file_path.read_text(encoding="utf-8")

    # Locate the video-level results section.
    match = re.search(
        r"VIDEO[- ]LEVEL RESULTS(.*?)(?=\n[A-Z][A-Z ]{3,}\n[-=]+|\Z)",
        content,
        re.IGNORECASE | re.DOTALL
    )

    if not match:
        raise ValueError(
            f"Could not find VIDEO-LEVEL RESULTS in {file_path.name}"
        )

    section = match.group(1)

    def get_metric(name):
        result = re.search(
            rf"{name}\s*:\s*([0-9.]+)\s*%?",
            section,
            re.IGNORECASE
        )
        if not result:
            raise ValueError(f"Could not find {name} in {file_path.name}")
        return float(result.group(1))

    threshold_match = re.search(
        r"(?:Decision\s+)?threshold\s*:\s*([0-9.]+)",
        section,
        re.IGNORECASE
    )

    threshold = float(threshold_match.group(1)) if threshold_match else None

    return {
        "threshold": threshold,
        "accuracy": get_metric("Accuracy"),
        "precision": get_metric("Precision"),
        "recall": get_metric("Recall"),
        "f1": get_metric("F1-score"),
    }


def main():
    print("=" * 65)
    print("TRUTHLENS AI - V1 VS V2 TEST COMPARISON")
    print("=" * 65)

    print("\nReading V1 and V2 evaluation reports...")

    v1 = extract_video_metrics(V1_REPORT)
    v2 = extract_video_metrics(V2_REPORT)

    # V1 and V2 thresholds were selected using validation data.
    v1_threshold = 0.30
    v2_threshold = 0.40

    print("\nVIDEO-LEVEL TEST COMPARISON")
    print("-" * 65)
    print(f"{'Metric':<20}{'V1':<18}{'V2':<18}")
    print("-" * 65)

    metrics = [
        ("Threshold", v1_threshold, v2_threshold),
        ("Accuracy (%)", v1["accuracy"], v2["accuracy"]),
        ("Precision", v1["precision"], v2["precision"]),
        ("Recall", v1["recall"], v2["recall"]),
        ("F1-score", v1["f1"], v2["f1"]),
    ]

    lines = [
        "TRUTHLENS AI - V1 VS V2 VISUAL TEST COMPARISON",
        "=" * 65,
        "",
        "Evaluation: Reserved stratified test split",
        "Test videos: 30 (15 real, 15 fake)",
        "Thresholds selected using validation data only.",
        "",
        "VIDEO-LEVEL TEST RESULTS",
        "-" * 65,
        f"{'Metric':<20}{'V1':<18}{'V2':<18}",
        "-" * 65,
    ]

    for name, value1, value2 in metrics:
        if name == "Threshold":
            row = f"{name:<20}{value1:<18.2f}{value2:<18.2f}"
        elif name == "Accuracy (%)":
            row = f"{name:<20}{value1:<18.2f}{value2:<18.2f}"
        else:
            row = f"{name:<20}{value1:<18.4f}{value2:<18.4f}"

        print(row)
        lines.append(row)

    lines.extend([
        "",
        "COMPARISON AND INTERPRETATION",
        "-" * 65,
    ])

    if v2["f1"] > v1["f1"]:
        conclusion = "V2 achieved a higher video-level F1-score."
    elif v1["f1"] > v2["f1"]:
        conclusion = "V1 achieved a higher video-level F1-score."
    else:
        conclusion = "Both models achieved the same video-level F1-score."

    lines.append(conclusion)

    if v2["accuracy"] > v1["accuracy"]:
        lines.append("V2 achieved higher video-level accuracy.")
    elif v1["accuracy"] > v2["accuracy"]:
        lines.append("V1 achieved higher video-level accuracy.")
    else:
        lines.append("Both models achieved the same video-level accuracy.")

    if v2["recall"] > v1["recall"]:
        lines.append("V2 detected a larger proportion of fake test videos.")
    elif v1["recall"] > v2["recall"]:
        lines.append("V1 detected a larger proportion of fake test videos.")
    else:
        lines.append("Both models had equal fake-video recall.")

    lines.extend([
        "",
        "SCIENTIFIC LIMITATIONS",
        "-" * 65,
        "1. The reserved test set contains only 30 videos.",
        "2. Results apply only to this dataset and experimental setup.",
        "3. Thresholds were selected using validation data, not test data.",
        "4. The models are experimental visual classifiers, not definitive",
        "   deepfake detectors.",
        "5. Differences between models should be interpreted cautiously.",
        "",
        "SOURCE REPORTS",
        "-" * 65,
        V1_REPORT.name,
        V2_REPORT.name,
        "",
        "Comparison report generated successfully.",
    ])

    OUTPUT_REPORT.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 65)
    print("Comparison report saved:")
    print(OUTPUT_REPORT)
    print("=" * 65)


if __name__ == "__main__":
    main()
