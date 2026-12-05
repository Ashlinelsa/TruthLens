
import csv
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k"

REAL_DIR = DATASET_DIR / "Real"
FAKE_DIR = DATASET_DIR / "Fake"

REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

DETAIL_REPORT = REPORT_DIR / "dataset_resolution_details.csv"
SUMMARY_REPORT = REPORT_DIR / "dataset_resolution_analysis.txt"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def analyze_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    if width <= 0 or height <= 0:
        return None

    return {
        "width": width,
        "height": height,
        "resolution": width * height
    }


def collect_videos(folder, label):
    results = []

    if not folder.exists():
        print(f"[WARNING] Folder not found: {folder}")
        return results

    videos = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    print(f"\nAnalyzing {label} videos: {len(videos)}")

    for index, video_path in enumerate(videos, start=1):
        data = analyze_video(video_path)

        if data is None:
            print(f"[SKIPPED] {video_path.name}")
            continue

        results.append({
            "video": video_path.name,
            "label": label,
            "width": data["width"],
            "height": data["height"],
            "resolution": data["resolution"]
        })

        if index % 20 == 0 or index == len(videos):
            print(f"Processed {index}/{len(videos)}")

    return results


def calculate_statistics(rows, label):
    selected = [row for row in rows if row["label"] == label]

    if not selected:
        return None

    widths = [row["width"] for row in selected]
    heights = [row["height"] for row in selected]
    resolutions = [row["resolution"] for row in selected]

    return {
        "count": len(selected),
        "average_width": np.mean(widths),
        "average_height": np.mean(heights),
        "median_width": np.median(widths),
        "median_height": np.median(heights),
        "average_resolution": np.mean(resolutions),
        "min_width": min(widths),
        "max_width": max(widths),
        "min_height": min(heights),
        "max_height": max(heights)
    }


def main():
    print("=" * 60)
    print("TRUTHLENS AI - DATASET RESOLUTION ANALYSIS")
    print("=" * 60)

    real_results = collect_videos(REAL_DIR, "Real")
    fake_results = collect_videos(FAKE_DIR, "Fake")

    all_results = real_results + fake_results

    if not all_results:
        print("\n[ERROR] No readable videos found.")
        return

    # Save individual video measurements.
    with open(DETAIL_REPORT, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video", "label", "width", "height", "resolution"
            ]
        )
        writer.writeheader()
        writer.writerows(all_results)

    real_stats = calculate_statistics(all_results, "Real")
    fake_stats = calculate_statistics(all_results, "Fake")

    lines = [
        "TRUTHLENS AI - DATASET RESOLUTION ANALYSIS",
        "=" * 60,
        "",
        f"Total readable videos: {len(all_results)}",
        f"Real videos: {len(real_results)}",
        f"Fake videos: {len(fake_results)}",
        ""
    ]

    for label, stats in [("REAL", real_stats), ("FAKE", fake_stats)]:
        if stats is None:
            lines.append(f"{label}: No readable videos.")
            continue

        lines.extend([
            f"{label} VIDEO STATISTICS",
            "-" * 40,
            f"Video count: {stats['count']}",
            f"Average width: {stats['average_width']:.2f}",
            f"Average height: {stats['average_height']:.2f}",
            f"Median width: {stats['median_width']:.0f}",
            f"Median height: {stats['median_height']:.0f}",
            f"Average pixel resolution: {stats['average_resolution']:.0f}",
            f"Width range: {stats['min_width']} - {stats['max_width']}",
            f"Height range: {stats['min_height']} - {stats['max_height']}",
            ""
        ])

    if real_stats and fake_stats:
        width_difference = (
            fake_stats["average_width"] - real_stats["average_width"]
        )
        height_difference = (
            fake_stats["average_height"] - real_stats["average_height"]
        )

        lines.extend([
            "REAL VS FAKE COMPARISON",
            "-" * 40,
            f"Average width difference (Fake - Real): {width_difference:.2f}",
            f"Average height difference (Fake - Real): {height_difference:.2f}",
            "",
            "INTERPRETATION",
            "-" * 40,
            "Large differences may indicate dataset resolution bias.",
            "Resolution differences alone do not prove manipulation.",
            "Further analysis is required before drawing conclusions."
        ])

    SUMMARY_REPORT.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 60)
    print("\n".join(lines))
    print("\nDetailed CSV saved:", DETAIL_REPORT)
    print("Summary report saved:", SUMMARY_REPORT)
    print("\nResolution analysis completed successfully!")


if __name__ == "__main__":
    main()
