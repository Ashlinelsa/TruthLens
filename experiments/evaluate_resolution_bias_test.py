
from pathlib import Path
import csv

import cv2
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

DETAIL_FILE = PROJECT_DIR / "reports" / "training_dataset_bias_details.csv"
SPLIT_FILE = PROJECT_DIR / "reports" / "dataset_split_stratified.csv"
REPORT_FILE = PROJECT_DIR / "reports" / "resolution_bias_test_evaluation.txt"

SEED = 42

FEATURE_NAMES = [
    "width",
    "height",
    "resolution_pixels"
]


def normalize_label(value):
    """
    Dataset label mapping:
    0 = Real
    1 = Fake
    """

    value = str(value).strip()

    if value in {"0", "Real", "real"}:
        return "Real"

    if value in {"1", "Fake", "fake"}:
        return "Fake"

    raise ValueError(f"Unknown label: {value}")


def load_training_data():
    rows = []

    with open(DETAIL_FILE, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {
            "video",
            "label",
            "width",
            "height",
            "resolution_pixels"
        }

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"Missing columns in training CSV. Found: {reader.fieldnames}"
            )

        for item in reader:
            label = normalize_label(item["label"])

            features = [
                float(item[name])
                for name in FEATURE_NAMES
            ]

            if not np.isfinite(features).all() or min(features) <= 0:
                raise ValueError("Invalid training resolution values.")

            rows.append((features, label))

    real_count = sum(row[1] == "Real" for row in rows)
    fake_count = sum(row[1] == "Fake" for row in rows)

    if len(rows) != 140 or real_count != 70 or fake_count != 70:
        raise ValueError(
            f"Unexpected training data: total={len(rows)}, "
            f"real={real_count}, fake={fake_count}"
        )

    return rows


def load_test_data():
    split_rows = []

    with open(SPLIT_FILE, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {"video_id", "label", "split"}

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"Missing columns in split CSV: {reader.fieldnames}"
            )

        for item in reader:
            if item["split"].strip().lower() == "test":
                split_rows.append(item)

    if len(split_rows) != 30:
        raise ValueError(
            f"Expected 30 test videos, found {len(split_rows)}."
        )

    video_index = {}

    for folder_name in ["Real", "Fake"]:
        folder = (
            PROJECT_DIR
            / "datasets"
            / "deepfake-video-9.6k"
            / folder_name
        )

        for video in folder.iterdir():
            if video.is_file() and video.suffix.lower() == ".mp4":
                video_index[video.stem] = video

    rows = []
    processed_ids = set()

    for item in split_rows:
        video_id = Path(item["video_id"]).stem
        label = normalize_label(item["label"])

        if video_id in processed_ids:
            raise ValueError(f"Duplicate test video ID: {video_id}")

        processed_ids.add(video_id)

        if video_id not in video_index:
            raise FileNotFoundError(
                f"Test video not found: {video_id}"
            )

        video_path = video_index[video_id]

        capture = cv2.VideoCapture(str(video_path))

        try:
            if not capture.isOpened():
                raise RuntimeError(
                    f"Could not open test video: {video_path}"
                )

            width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)

        finally:
            capture.release()

        width = float(width)
        height = float(height)

        features = [
            width,
            height,
            width * height
        ]

        if not np.isfinite(features).all() or min(features) <= 0:
            raise ValueError(
                f"Invalid resolution for test video: {video_id}"
            )

        rows.append((features, label))

    real_count = sum(row[1] == "Real" for row in rows)
    fake_count = sum(row[1] == "Fake" for row in rows)

    if real_count != 15 or fake_count != 15:
        raise ValueError(
            f"Unexpected test distribution: "
            f"real={real_count}, fake={fake_count}"
        )

    return rows


def main():
    print("=" * 65)
    print("TRUTHLENS AI - INDEPENDENT RESOLUTION BIAS TEST")
    print("=" * 65)

    if not DETAIL_FILE.exists():
        raise FileNotFoundError(DETAIL_FILE)

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(SPLIT_FILE)

    print("\nLoading training videos...")
    train_rows = load_training_data()

    print("Loading reserved test videos...")
    test_rows = load_test_data()

    X_train = np.array(
        [row[0] for row in train_rows],
        dtype=np.float64
    )

    y_train = np.array([
        1 if row[1] == "Fake" else 0
        for row in train_rows
    ])

    X_test = np.array(
        [row[0] for row in test_rows],
        dtype=np.float64
    )

    y_test = np.array([
        1 if row[1] == "Fake" else 0
        for row in test_rows
    ])

    print("\nTRAINING SET")
    print("Videos:", len(train_rows))
    print("Real:", int(np.sum(y_train == 0)))
    print("Fake:", int(np.sum(y_train == 1)))

    print("\nTEST SET")
    print("Videos:", len(test_rows))
    print("Real:", int(np.sum(y_test == 0)))
    print("Fake:", int(np.sum(y_test == 1)))

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED
        )
    )

    print("\nTraining resolution-only model...")
    model.fit(X_train, y_train)

    print("Evaluating on reserved test videos...")
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0
    )

    lines = [
        "TRUTHLENS AI - INDEPENDENT RESOLUTION BIAS TEST",
        "=" * 65,
        "",
        "Model: StandardScaler + Logistic Regression",
        "Features: Width, height, pixel resolution",
        "Training: 140 training videos",
        "Testing: 30 reserved test videos",
        "",
        "TEST RESULTS",
        "-" * 65,
        f"Accuracy : {accuracy:.4f}",
        f"Precision: {precision:.4f}",
        f"Recall   : {recall:.4f}",
        f"F1-score : {f1:.4f}",
        "",
        "CONFUSION MATRIX",
        "-" * 65,
        "Rows = Actual (Real, Fake)",
        "Columns = Predicted (Real, Fake)",
        str(matrix),
        "",
        "CLASSIFICATION REPORT",
        "-" * 65,
        report,
        "INTERPRETATION",
        "-" * 65,
        "This experiment evaluates resolution-only prediction",
        "on the reserved test videos.",
        "",
        "Strong test performance suggests resolution is",
        "associated with labels beyond the training subset.",
        "",
        "Weak test performance suggests the training",
        "resolution pattern may not generalize reliably.",
        "",
        "This experiment does not prove that ResNet18 uses",
        "resolution or that resolution causes its errors.",
        "",
        "Only 30 test videos are available, so results are uncertain."
    ]

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "\n".join(lines))

    print("\nReport saved:", REPORT_FILE)
    print("\nIndependent resolution test completed!")


if __name__ == "__main__":
    main()
