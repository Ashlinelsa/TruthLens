
from pathlib import Path
import csv
import random

import cv2
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parent.parent

SPLIT_FILE = PROJECT_DIR / "reports" / "dataset_split_stratified.csv"
DETAIL_FILE = PROJECT_DIR / "reports" / "visual_bias_features.csv"
REPORT_FILE = PROJECT_DIR / "reports" / "visual_bias_experiment.txt"

REAL_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k" / "Real"
FAKE_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k" / "Fake"

IMAGE_SIZE = (224, 224)
FRAMES_PER_VIDEO = 3
SEED = 42

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def normalize_label(value):
    value = str(value).strip().lower()

    if value in {"real", "0"}:
        return "Real"

    if value in {"fake", "1"}:
        return "Fake"

    return None


def load_video_index():
    index = {}

    for folder in [REAL_DIR, FAKE_DIR]:
        if not folder.exists():
            continue

        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                key = path.stem.lower()

                if key in index:
                    raise ValueError(f"Duplicate filename: {path.name}")

                index[key] = path

    return index


def extract_frame_features(frame):
    resized = cv2.resize(frame, IMAGE_SIZE)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    sharpness = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    mean_blue = float(np.mean(resized[:, :, 0]))
    mean_green = float(np.mean(resized[:, :, 1]))
    mean_red = float(np.mean(resized[:, :, 2]))

    mean_saturation = float(np.mean(hsv[:, :, 1]))
    mean_value = float(np.mean(hsv[:, :, 2]))

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "mean_blue": mean_blue,
        "mean_green": mean_green,
        "mean_red": mean_red,
        "mean_saturation": mean_saturation,
        "mean_value": mean_value
    }


def extract_video_features(path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        return None

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_count <= 0:
        cap.release()
        return None

    positions = np.linspace(
        0,
        frame_count - 1,
        min(FRAMES_PER_VIDEO, frame_count),
        dtype=int
    )

    frame_features = []

    for position in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        success, frame = cap.read()

        if not success:
            continue

        features = extract_frame_features(frame)
        frame_features.append(features)

    cap.release()

    if not frame_features:
        return None

    result = {}

    for key in frame_features[0]:
        result[key] = float(
            np.mean([item[key] for item in frame_features])
        )

    return result


def main():
    print("=" * 65)
    print("TRUTHLENS AI - VISUAL DATASET BIAS EXPERIMENT")
    print("=" * 65)

    random.seed(SEED)
    np.random.seed(SEED)

    if not SPLIT_FILE.exists():
        print("[ERROR] Stratified split file not found.")
        return

    video_index = load_video_index()

    rows = []
    missing = []
    invalid = []

    with open(SPLIT_FILE, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for item in reader:
            if item["split"].strip().lower() != "train":
                continue

            label = normalize_label(item["label"])

            if label is None:
                print("[ERROR] Unknown label:", item["label"])
                return

            video_id = Path(item["video_id"]).stem.lower()
            frame_folder = Path(item["frame_folder"]).name.lower()

            path = video_index.get(video_id)

            if path is None:
                path = video_index.get(frame_folder)

            if path is None:
                missing.append(item["video_id"])
                continue

            features = extract_video_features(path)

            if features is None:
                invalid.append(path.name)
                continue

            rows.append({
                "video": path.name,
                "label": label,
                **features
            })

            print(
                f"[PROCESSED] {len(rows)}/140 - "
                f"{path.name}"
            )

    print("\nSuccessfully processed:", len(rows))
    print("Missing videos:", len(missing))
    print("Invalid videos:", len(invalid))

    if missing or invalid:
        print("[ERROR] Incomplete dataset. Experiment stopped.")
        return

    real_count = sum(row["label"] == "Real" for row in rows)
    fake_count = sum(row["label"] == "Fake" for row in rows)

    if real_count != 70 or fake_count != 70:
        print("[ERROR] Expected 70 Real and 70 Fake training videos.")
        return

    feature_names = [
        "brightness",
        "contrast",
        "sharpness",
        "mean_blue",
        "mean_green",
        "mean_red",
        "mean_saturation",
        "mean_value"
    ]

    with open(DETAIL_FILE, "w", newline="", encoding="utf-8") as file:
        fields = ["video", "label"] + feature_names
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    X = np.array([
        [row[name] for name in feature_names]
        for row in rows
    ], dtype=np.float64)

    y = np.array([
        1 if row["label"] == "Fake" else 0
        for row in rows
    ])

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),
        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),
        "f1": make_scorer(
            f1_score,
            zero_division=0
        )
    }

    print("\nRunning 5-fold cross-validation...")

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    lines = [
        "TRUTHLENS AI - VISUAL DATASET BIAS EXPERIMENT",
        "=" * 65,
        "",
        "Dataset: Stratified training subset",
        f"Total videos: {len(rows)}",
        f"Real videos: {real_count}",
        f"Fake videos: {fake_count}",
        f"Frames sampled per video: up to {FRAMES_PER_VIDEO}",
        "",
        "MODEL",
        "-" * 65,
        "StandardScaler + Logistic Regression",
        "Input: Basic image brightness, contrast, sharpness and color",
        "Evaluation: 5-fold stratified cross-validation",
        "",
        "CROSS-VALIDATION RESULTS",
        "-" * 65
    ]

    for metric in scoring:
        values = results[f"test_{metric}"]

        lines.extend([
            f"{metric.capitalize()}:",
            f"  Mean: {np.mean(values):.4f}",
            f"  Standard deviation: {np.std(values):.4f}"
        ])

    lines.extend([
        "",
        "INTERPRETATION",
        "-" * 65,
        "This experiment tests whether simple image statistics",
        "contain information associated with the Real/Fake labels.",
        "",
        "A high score may indicate dataset-level visual shortcuts.",
        "It does not prove that the deepfake classifier uses them.",
        "",
        "A low score does not prove that the dataset is unbiased.",
        "This experiment does not directly test facial manipulation.",
        "",
        "Cross-validation is performed at video level.",
        "No test-set videos are used in this experiment."
    ])

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "\n".join(lines))

    print("\nFeature CSV saved:", DETAIL_FILE)
    print("Experiment report saved:", REPORT_FILE)
    print("\nVisual bias experiment completed!")


if __name__ == "__main__":
    main()
