
from pathlib import Path
import csv

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

SPLIT_FILE = PROJECT_DIR / "reports" / "dataset_split_stratified.csv"
REPORT_FILE = PROJECT_DIR / "reports" / "test_resolution_distribution.txt"
DETAIL_FILE = PROJECT_DIR / "reports" / "test_resolution_details.csv"

DATASET_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k"


def normalize_label(value):
    value = str(value).strip()

    if value in {"0", "Real", "real"}:
        return "Real"

    if value in {"1", "Fake", "fake"}:
        return "Fake"

    raise ValueError(f"Unknown label: {value}")


def main():
    print("=" * 65)
    print("TRUTHLENS AI - TEST SET RESOLUTION DISTRIBUTION")
    print("=" * 65)

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(SPLIT_FILE)

    video_index = {}

    for folder_name in ["Real", "Fake"]:
        folder = DATASET_DIR / folder_name

        for video in folder.iterdir():
            if video.is_file() and video.suffix.lower() == ".mp4":
                video_index[video.stem] = video

    test_rows = []

    with open(SPLIT_FILE, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for item in reader:
            if item["split"].strip().lower() == "test":
                test_rows.append(item)

    if len(test_rows) != 30:
        raise ValueError(
            f"Expected 30 test videos, found {len(test_rows)}"
        )

    details = []

    for item in test_rows:
        video_id = Path(item["video_id"]).stem
        label = normalize_label(item["label"])

        if video_id not in video_index:
            raise FileNotFoundError(f"Missing video: {video_id}")

        video_path = video_index[video_id]

        capture = cv2.VideoCapture(str(video_path))

        try:
            if not capture.isOpened():
                raise RuntimeError(f"Could not open: {video_path}")

            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        finally:
            capture.release()

        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid resolution: {video_id}")

        details.append({
            "video": video_path.name,
            "label": label,
            "width": width,
            "height": height,
            "resolution_pixels": width * height
        })

    if len(details) != 30:
        raise ValueError("Not all test videos were analyzed.")

    def calculate_stats(label):
        values = [
            row for row in details
            if row["label"] == label
        ]

        pixels = np.array([
            row["resolution_pixels"] for row in values
        ])

        widths = np.array([
            row["width"] for row in values
        ])

        heights = np.array([
            row["height"] for row in values
        ])

        return {
            "count": len(values),
            "mean_width": np.mean(widths),
            "median_width": np.median(widths),
            "mean_height": np.mean(heights),
            "median_height": np.median(heights),
            "mean_pixels": np.mean(pixels),
            "median_pixels": np.median(pixels),
            "min_pixels": np.min(pixels),
            "max_pixels": np.max(pixels)
        }

    real = calculate_stats("Real")
    fake = calculate_stats("Fake")

    lines = [
        "TRUTHLENS AI - TEST SET RESOLUTION DISTRIBUTION",
        "=" * 65,
        "",
        "Total test videos: 30",
        f"Real videos: {real['count']}",
        f"Fake videos: {fake['count']}",
        "",
        "REAL VIDEO RESOLUTION",
        "-" * 65,
        f"Average width: {real['mean_width']:.2f}",
        f"Median width: {real['median_width']:.2f}",
        f"Average height: {real['mean_height']:.2f}",
        f"Median height: {real['median_height']:.2f}",
        f"Average pixel resolution: {real['mean_pixels']:.2f}",
        f"Median pixel resolution: {real['median_pixels']:.2f}",
        f"Minimum pixels: {real['min_pixels']}",
        f"Maximum pixels: {real['max_pixels']}",
        "",
        "FAKE VIDEO RESOLUTION",
        "-" * 65,
        f"Average width: {fake['mean_width']:.2f}",
        f"Median width: {fake['median_width']:.2f}",
        f"Average height: {fake['mean_height']:.2f}",
        f"Median height: {fake['median_height']:.2f}",
        f"Average pixel resolution: {fake['mean_pixels']:.2f}",
        f"Median pixel resolution: {fake['median_pixels']:.2f}",
        f"Minimum pixels: {fake['min_pixels']}",
        f"Maximum pixels: {fake['max_pixels']}",
        "",
        "DIFFERENCE (FAKE - REAL)",
        "-" * 65,
        f"Average width difference: "
        f"{fake['mean_width'] - real['mean_width']:.2f}",
        f"Average height difference: "
        f"{fake['mean_height'] - real['mean_height']:.2f}",
        f"Average pixel resolution difference: "
        f"{fake['mean_pixels'] - real['mean_pixels']:.2f}",
        "",
        "INTERPRETATION",
        "-" * 65,
        "This report describes resolution differences in the",
        "reserved test set.",
        "",
        "It helps determine whether the training-set resolution",
        "pattern is also present in the test set.",
        "",
        "Descriptive differences do not establish causation."
    ]

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    with open(
        DETAIL_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video",
                "label",
                "width",
                "height",
                "resolution_pixels"
            ]
        )

        writer.writeheader()
        writer.writerows(details)

    print("\n" + "\n".join(lines))

    print("\nDetailed CSV saved:", DETAIL_FILE)
    print("Summary report saved:", REPORT_FILE)

    print("\nTest resolution analysis completed!")


if __name__ == "__main__":
    main()
