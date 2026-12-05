
from pathlib import Path
import re

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MATCHED_FILE = (
    PROJECT_ROOT / "reports"
    / "test_resolution_matched_pairs.csv"
)

PREDICTION_FILE = (
    PROJECT_ROOT / "reports"
    / "pretrained_visual_test_evaluation_stratified_v2.txt"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "reports"
    / "v2_matched_test_evaluation.txt"
)

THRESHOLD = 0.40


def main():

    print("=" * 65)
    print("TRUTHLENS AI - V2 MATCHED TEST EVALUATION")
    print("=" * 65)

    if not MATCHED_FILE.exists():
        raise FileNotFoundError(MATCHED_FILE)

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(PREDICTION_FILE)

    matched_df = pd.read_csv(MATCHED_FILE)

    required_columns = {"real_video", "fake_video"}

    if not required_columns.issubset(matched_df.columns):
        raise ValueError(
            "Matched-pair CSV is missing required columns."
        )

    report_text = PREDICTION_FILE.read_text(
        encoding="utf-8"
    )

    pattern = re.compile(
        r"([^\\/\r\n]+): Actual=(\d+), "
        r"Predicted=(\d+), "
        r"Fake probability=([0-9.]+), "
        r"Frames=(\d+)"
    )

    predictions = {}

    for match in pattern.finditer(report_text):

        video_name = match.group(1).strip()

        predictions[Path(video_name).stem] = {
            "actual": int(match.group(2)),
            "predicted": int(match.group(3)),
            "fake_probability": float(match.group(4)),
            "frames": int(match.group(5))
        }

    if not predictions:
        raise ValueError(
            "No individual video predictions were found."
        )

    y_true = []
    y_pred = []
    result_rows = []

    for _, pair in matched_df.iterrows():

        real_name = Path(
            str(pair["real_video"])
        ).stem

        fake_name = Path(
            str(pair["fake_video"])
        ).stem

        if real_name not in predictions:
            raise ValueError(
                f"Missing V2 prediction for Real video: {real_name}"
            )

        if fake_name not in predictions:
            raise ValueError(
                f"Missing V2 prediction for Fake video: {fake_name}"
            )

        real_result = predictions[real_name]
        fake_result = predictions[fake_name]

        if real_result["actual"] != 0:
            raise ValueError(
                f"Incorrect actual label for Real video: {real_name}"
            )

        if fake_result["actual"] != 1:
            raise ValueError(
                f"Incorrect actual label for Fake video: {fake_name}"
            )

        for name, result in [
            (real_name, real_result),
            (fake_name, fake_result)
        ]:

            y_true.append(result["actual"])
            y_pred.append(result["predicted"])

            result_rows.append({
                "video": name,
                "actual": result["actual"],
                "predicted": result["predicted"],
                "fake_probability": result["fake_probability"],
                "frames": result["frames"]
            })

    if len(y_true) != len(matched_df) * 2:
        raise ValueError("Unexpected number of matched predictions.")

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

    real_correct = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == 0 and predicted == 0
    )

    real_incorrect = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == 0 and predicted == 1
    )

    fake_correct = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == 1 and predicted == 1
    )

    fake_incorrect = sum(
        1 for actual, predicted in zip(y_true, y_pred)
        if actual == 1 and predicted == 0
    )

    lines = [
        "TRUTHLENS AI - V2 MATCHED TEST EVALUATION",
        "=" * 65,
        "",
        "Model: pretrained_visual_model_stratified_v2.pth",
        "Evaluation source: Existing V2 individual video predictions",
        "Matching method: Hungarian algorithm",
        "Matching criterion: Maximum 10% pixel-resolution difference",
        f"Decision threshold: {THRESHOLD:.2f}",
        "Threshold selected using validation data only.",
        "",
        f"Matched pairs: {len(matched_df)}",
        f"Real videos: {len(matched_df)}",
        f"Fake videos: {len(matched_df)}",
        f"Total evaluated videos: {len(y_true)}",
        "",
        "VIDEO-LEVEL RESULTS",
        "-" * 65,
        f"Accuracy: {accuracy * 100:.2f}%",
        f"Precision: {precision:.4f}",
        f"Recall: {recall:.4f}",
        f"F1-score: {f1:.4f}",
        "",
        "Confusion Matrix:",
        str(matrix),
        "",
        "CLASSIFICATION REPORT",
        "-" * 65,
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Real", "Fake"],
            zero_division=0
        ),
        "CLASS-WISE RESULTS",
        "-" * 65,
        f"Real correctly classified: {real_correct}/{len(matched_df)}",
        f"Real incorrectly classified: {real_incorrect}/{len(matched_df)}",
        f"Fake correctly classified: {fake_correct}/{len(matched_df)}",
        f"Fake incorrectly classified: {fake_incorrect}/{len(matched_df)}",
        "",
        "INDIVIDUAL VIDEO RESULTS",
        "-" * 65
    ]

    for result in result_rows:

        label = (
            "Real" if result["actual"] == 0 else "Fake"
        )

        prediction = (
            "Real" if result["predicted"] == 0 else "Fake"
        )

        lines.append(
            f"{result['video']}: "
            f"Actual={label}, "
            f"Predicted={prediction}, "
            f"Fake probability={result['fake_probability']:.4f}"
        )

    lines.extend([
        "",
        "LIMITATIONS",
        "-" * 65,
        "This is a small diagnostic subset of the reserved test set.",
        "Matching controls only original pixel resolution.",
        "Other possible confounding factors remain uncontrolled.",
        "Results are not a replacement for the full test evaluation.",
        "No model retraining or threshold tuning was performed.",
        "",
        "The results do not establish whether the model relies",
        "on resolution or any other individual dataset feature."
    ])

    report = "\n".join(lines)

    OUTPUT_FILE.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)

    print("\nReport saved:", OUTPUT_FILE)

    print("\nMatched V2 evaluation completed.")


if __name__ == "__main__":
    main()
