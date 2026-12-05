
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

DETAIL_CSV = REPORT_DIR / "dataset_bitrate_details.csv"
SUMMARY_TXT = REPORT_DIR / "dataset_bitrate_analysis.txt"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def inspect_video(video_path):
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

    file_size = video_path.stat().st_size

    # Approximate total file bitrate, including audio and container overhead.
    bitrate_kbps = (file_size * 8) / duration / 1000

    return {
        "duration_seconds": duration,
        "file_size_bytes": file_size,
        "file_size_mb": file_size / (1024 * 1024),
        "estimated_total_bitrate_kbps": bitrate_kbps
    }


def analyze_folder(folder, label):
    results = []

    if not folder.exists():
        print(f"[WARNING] Folder not found: {folder}")
        return results

    videos = sorted(
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    print(f"\nAnalyzing {label} videos: {len(videos)}")

    for index, video_path in enumerate(videos, start=1):
        data = inspect_video(video_path)

        if data is None:
            print(f"[SKIPPED] {video_path.name}")
            continue

        results.append({
            "video": video_path.name,
            "label": label,
            "duration_seconds": round(data["duration_seconds"], 3),
            "file_size_bytes": data["file_size_bytes"],
            "file_size_mb": round(data["file_size_mb"], 3),
            "estimated_total_bitrate_kbps": round(
                data["estimated_total_bitrate_kbps"], 2
            )
        })

        if index % 20 == 0 or index == len(videos):
            print(f"Processed {index}/{len(videos)}")

    return results


def calculate_stats(results, label, field):
    values = [
        row[field]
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
    print("TRUTHLENS AI - VIDEO BITRATE ANALYSIS")
    print("=" * 60)

    real_results = analyze_folder(REAL_DIR, "Real")
    fake_results = analyze_folder(FAKE_DIR, "Fake")

    all_results = real_results + fake_results

    if not all_results:
        print("\n[ERROR] No valid videos found.")
        return

    fieldnames = [
        "video",
        "label",
        "duration_seconds",
        "file_size_bytes",
        "file_size_mb",
        "estimated_total_bitrate_kbps"
    ]

    with open(DETAIL_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    lines = [
        "TRUTHLENS AI - VIDEO BITRATE ANALYSIS",
        "=" * 60,
        "",
        f"Total readable videos: {len(all_results)}",
        f"Real videos: {len(real_results)}",
        f"Fake videos: {len(fake_results)}",
        ""
    ]

    metrics = [
        ("file_size_mb", "FILE SIZE", "MB"),
        (
            "estimated_total_bitrate_kbps",
            "ESTIMATED TOTAL BITRATE",
            "kbps"
        )
    ]

    for field, title, unit in metrics:
        lines.extend([
            title,
            "-" * 40
        ])

        for label in ["Real", "Fake"]:
            stats = calculate_stats(all_results, label, field)

            if stats is None:
                lines.append(f"{label}: No valid measurements")
                continue

            lines.extend([
                f"{label} video count: {stats['count']}",
                f"Average: {stats['average']:.2f} {unit}",
                f"Median: {stats['median']:.2f} {unit}",
                f"Minimum: {stats['minimum']:.2f} {unit}",
                f"Maximum: {stats['maximum']:.2f} {unit}",
                f"Standard deviation: {stats['std']:.2f} {unit}",
                ""
            ])

        real_stats = calculate_stats(all_results, "Real", field)
        fake_stats = calculate_stats(all_results, "Fake", field)

        if real_stats and fake_stats:
            difference = fake_stats["average"] - real_stats["average"]
            lines.append(
                f"Average difference (Fake - Real): "
                f"{difference:.2f} {unit}"
            )
            lines.append("")

    lines.extend([
        "IMPORTANT LIMITATION",
        "-" * 40,
        "Bitrate is estimated as file size multiplied by 8, divided",
        "by video duration. It represents total file bitrate, not",
        "video-stream bitrate alone. It includes audio and container",
        "overhead. It is a preliminary dataset diagnostic.",
        "",
        "Differences do not prove that the classifier uses bitrate.",
        "Further controlled experiments are required."
    ])

    SUMMARY_TXT.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "\n".join(lines))

    print("\nDetailed CSV saved:", DETAIL_CSV)
    print("Summary report saved:", SUMMARY_TXT)
    print("\nBitrate analysis completed successfully!")


if __name__ == "__main__":
    main()
