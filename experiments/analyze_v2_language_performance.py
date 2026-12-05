
from pathlib import Path
import re

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "reports"
    / "pretrained_visual_test_evaluation_stratified_v2.txt"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "reports"
    / "v2_language_performance_analysis.txt"
)

CSV_FILE = (
    PROJECT_ROOT / "reports"
    / "v2_language_performance_details.csv"
)

EXPECTED_LANGUAGES = [
    "arabic",
    "english",
    "german",
    "hindi"
]


def main():

    print("=" * 65)
    print("TRUTHLENS AI - V2 LANGUAGE-WISE PERFORMANCE ANALYSIS")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    report_text = INPUT_FILE.read_text(
        encoding="utf-8"
    )

    pattern = re.compile(
        r"([^\\/\r\n]+): Actual=(\d+), "
        r"Predicted=(\d+), "
        r"Fake probability=([0-9.]+), "
        r"Frames=(\d+)"
    )

    records = []

    for match in pattern.finditer(report_text):

        video_name = Path(match.group(1).strip()).stem

        actual = int(match.group(2))
        predicted = int(match.group(3))
        fake_probability = float(match.group(4))
        frames = int(match.group(5))

        language = video_name.split("_")[0].lower()

        if language not in EXPECTED_LANGUAGES:
            raise ValueError(
                f"Unknown language in video name: {video_name}"
            )

        records.append({
            "video": video_name,
            "language": language,
            "actual": actual,
            "predicted": predicted,
            "fake_probability": fake_probability,
            "frames": frames
        })

    if not records:
        raise ValueError(
            "No individual video predictions found."
        )

    df = pd.DataFrame(records)

    if df["video"].duplicated().any():
        raise ValueError("Duplicate video predictions detected.")

    if not set(df["actual"].unique()).issubset({0, 1}):
        raise ValueError("Invalid actual labels.")

    if not set(df["predicted"].unique()).issubset({0, 1}):
        raise ValueError("Invalid predicted labels.")

    lines = [
        "TRUTHLENS AI - V2 LANGUAGE-WISE PERFORMANCE ANALYSIS",
        "=" * 65,
        "",
        "Model: pretrained_visual_model_stratified_v2.pth",
        "Dataset: Reserved stratified test set",
        "Evaluation source: Existing individual video predictions",
        "Decision threshold: 0.40",
        "Threshold selected using validation data only.",
        "Retraining: No",
        "",
        f"Total evaluated videos: {len(df)}",
        "",
        "LANGUAGE-WISE RESULTS",
        "-" * 65
    ]

    summary_rows = []

    for language in EXPECTED_LANGUAGES:

        subset = df[df["language"] == language]

        if subset.empty:
            lines.extend([
                "",
                language.upper(),
                "No test videos available."
            ])
            continue

        y_true = subset["actual"].to_numpy()
        y_pred = subset["predicted"].to_numpy()

        accuracy = accuracy_score(y_true, y_pred)

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        real_count = int((y_true == 0).sum())
        fake_count = int((y_true == 1).sum())

        summary_rows.append({
            "language": language,
            "total_videos": len(subset),
            "real_videos": real_count,
            "fake_videos": fake_count,
            "accuracy": accuracy,
            "fake_precision": precision,
            "fake_recall": recall,
            "fake_f1": f1
        })

        lines.extend([
            "",
            language.upper(),
            "-" * 40,
            f"Total videos: {len(subset)}",
            f"Real videos: {real_count}",
            f"Fake videos: {fake_count}",
            f"Accuracy: {accuracy * 100:.2f}%",
            f"Fake precision: {precision:.4f}",
            f"Fake recall: {recall:.4f}",
            f"Fake F1-score: {f1:.4f}",
            "",
            "Confusion Matrix [Real, Fake]:",
            str(matrix)
        ])

    summary_df = pd.DataFrame(summary_rows)

    if len(summary_df) > 0:
        lines.extend([
            "",
            "LANGUAGE COMPARISON TABLE",
            "-" * 65,
            summary_df.to_string(
                index=False,
                formatters={
                    "accuracy": "{:.4f}".format,
                    "fake_precision": "{:.4f}".format,
                    "fake_recall": "{:.4f}".format,
                    "fake_f1": "{:.4f}".format
                }
            )
        ])

    lines.extend([
        "",
        "INTERPRETATION AND LIMITATIONS",
        "-" * 65,
        "Language-wise results describe performance on this test sample.",
        "The number of videos per language is small.",
        "Performance differences may be caused by dataset composition,",
        "video quality, manipulation types, or other confounding factors.",
        "These results do not establish that language itself causes",
        "a change in model performance.",
        "",
        "No model retraining or threshold tuning was performed."
    ])

    report = "\n".join(lines)

    OUTPUT_FILE.write_text(
        report,
        encoding="utf-8"
    )

    CSV_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        CSV_FILE,
        index=False,
        encoding="utf-8"
    )

    print("\n" + report)

    print("\nDetailed predictions saved:", CSV_FILE)
    print("Language analysis report saved:", OUTPUT_FILE)

    print("\nLanguage-wise analysis completed.")


if __name__ == "__main__":
    main()
