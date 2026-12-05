
from pathlib import Path
import csv

import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parent.parent

DETAIL_FILE = PROJECT_DIR / "reports" / "training_dataset_bias_details.csv"
REPORT_FILE = PROJECT_DIR / "reports" / "resolution_bias_experiment.txt"

SEED = 42


def main():
    print("=" * 65)
    print("TRUTHLENS AI - RESOLUTION-ONLY BIAS EXPERIMENT")
    print("=" * 65)

    if not DETAIL_FILE.exists():
        print("[ERROR] Training bias details CSV not found.")
        return

    rows = []

    with open(DETAIL_FILE, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {"video", "label", "width", "height", "resolution_pixels"}

        if not required.issubset(set(reader.fieldnames or [])):
            print("[ERROR] Required columns are missing.")
            print("Found columns:", reader.fieldnames)
            return

        for item in reader:
            try:
                label = item["label"].strip()

                if label not in {"Real", "Fake"}:
                    print("[ERROR] Unknown label:", label)
                    return

                width = float(item["width"])
                height = float(item["height"])
                pixels = float(item["resolution_pixels"])

                if not np.isfinite([width, height, pixels]).all():
                    print("[ERROR] Non-finite resolution value:", item["video"])
                    return

                if width <= 0 or height <= 0 or pixels <= 0:
                    print("[ERROR] Invalid resolution:", item["video"])
                    return

                rows.append({
                    "video": item["video"],
                    "label": label,
                    "width": width,
                    "height": height,
                    "resolution_pixels": pixels
                })

            except (ValueError, TypeError, KeyError) as error:
                print("[ERROR] Invalid CSV row:", error)
                return

    real_count = sum(row["label"] == "Real" for row in rows)
    fake_count = sum(row["label"] == "Fake" for row in rows)

    print("\nVideos loaded:", len(rows))
    print("Real videos:", real_count)
    print("Fake videos:", fake_count)

    if len(rows) != 140 or real_count != 70 or fake_count != 70:
        print("[ERROR] Expected exactly 140 videos: 70 Real and 70 Fake.")
        return

    feature_names = ["width", "height", "resolution_pixels"]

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

    print("\nFeatures used:", ", ".join(feature_names))
    print("Running 5-fold cross-validation...")

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    lines = [
        "TRUTHLENS AI - RESOLUTION-ONLY BIAS EXPERIMENT",
        "=" * 65,
        "",
        "Dataset: Stratified training subset",
        f"Total videos: {len(rows)}",
        f"Real videos: {real_count}",
        f"Fake videos: {fake_count}",
        "",
        "MODEL",
        "-" * 65,
        "StandardScaler + Logistic Regression",
        "Features: Width, height, total pixel resolution",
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
        "This experiment measures how much label information",
        "is associated with video resolution alone.",
        "",
        "High performance suggests resolution may be a useful",
        "dataset shortcut for distinguishing the two classes.",
        "",
        "It does not prove that the ResNet18 model uses resolution.",
        "It does not prove that resolution causes model errors.",
        "",
        "This is a training-subset experiment, not an independent",
        "test-set evaluation."
    ])

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "\n".join(lines))
    print("\nReport saved:", REPORT_FILE)
    print("\nResolution-only bias experiment completed!")


if __name__ == "__main__":
    main()
