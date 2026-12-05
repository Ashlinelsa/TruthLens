
from pathlib import Path
import csv
import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k"
REAL_DIR = DATASET_DIR / "Real"
FAKE_DIR = DATASET_DIR / "Fake"

REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

DETAIL_REPORT = REPORT_DIR / "dataset_duration_details.csv"
SUMMARY_REPORT = REPORT_DIR / "dataset_duration_analysis.txt"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def get_video_duration(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    cap.release()

    if (
        not np.isfinite(fps)
        or not np.isfinite(frame_count)
        or fps <= 0
        or frame_count <= 0
    ):
        return None

    duration = frame_count / fps

    if not np.isfinite(duration) or duration <= 0:
        return None

    return float(duration)


def analyze_folder(folder, label):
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
        duration = get_video_duration(video_path)

        if duration is None:
            print(f"[SKIPPED] {video_path.name}")
            continue

        results.append({
            "video": video_path.name,
            "label": label,
            "duration_seconds": round(duration, 3)
        })

        if index % 20 == 0 or index == len(videos):
            print(f"Processed {index}/{len(videos)}")

    return results


def calculate_stats(results, label):
    values = [
        row["duration_seconds"]
        for row in results
        if row["label"] == label
    ]

    if not values:
        return None

    return {
        "count": len(values),
        "average": float(np.mean(values)),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "std": float(np.std(values))
    }


def main():
    print("=" * 60)
    print("TRUTHLENS AI - VIDEO DURATION ANALYSIS")
    print("=" * 60)

    real_results = analyze_folder(REAL_DIR, "Real")
    fake_results = analyze_folder(FAKE_DIR, "Fake")

    all_results = real_results + fake_results

    if not all_results:
        print("\n[ERROR] No readable videos found.")
        return

    with open(DETAIL_REPORT, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video",
                "label",
                "duration_seconds"
            ]
        )
        writer.writeheader()
        writer.writerows(all_results)

    real_stats = calculate_stats(all_results, "Real")
    fake_stats = calculate_stats(all_results, "Fake")

    lines = [
        "TRUTHLENS AI - VIDEO DURATION ANALYSIS",
        "=" * 60,
        "",
        f"Total readable videos: {len(all_results)}",
        f"Real videos: {len(real_results)}",
        f"Fake videos: {len(fake_results)}",
        ""
    ]

    for label, stats in [
        ("REAL", real_stats),
        ("FAKE", fake_stats)
    ]:
        if stats is None:
            lines.append(f"{label}: No valid duration measurements.")
            continue

        lines.extend([
            f"{label} VIDEO STATISTICS",
            "-" * 40,
            f"Video count: {stats['count']}",
            f"Average duration: {stats['average']:.2f} seconds",
            f"Median duration: {stats['median']:.2f} seconds",
            f"Minimum duration: {stats['minimum']:.2f} seconds",
            f"Maximum duration: {stats['maximum']:.2f} seconds",
            f"Duration standard deviation: {stats['std']:.2f} seconds",
            ""
        ])

    if real_stats and fake_stats:
        difference = fake_stats["average"] - real_stats["average"]

        lines.extend([
            "REAL VS FAKE COMPARISON",
            "-" * 40,
            f"Average duration difference (Fake - Real): {difference:.2f} seconds",
            "",
            "INTERPRETATION",
            "-" * 40,
            "A large duration difference may indicate dataset bias.",
            "Duration differences alone do not prove manipulation.",
            "Further investigation is required."
        ])

    SUMMARY_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("\n".join(lines))

    print("\nDetailed CSV saved:", DETAIL_REPORT)
    print("Summary report saved:", SUMMARY_REPORT)
    print("\nDuration analysis completed successfully!")


if __name__ == "__main__":
    main()
