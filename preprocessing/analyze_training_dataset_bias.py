
from pathlib import Path
import csv
import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k"
REAL_DIR = DATASET_DIR / "Real"
FAKE_DIR = DATASET_DIR / "Fake"

SPLIT_FILE = PROJECT_DIR / "reports" / "dataset_split_stratified.csv"
REPORT_DIR = PROJECT_DIR / "reports"

DETAIL_CSV = REPORT_DIR / "training_dataset_bias_details.csv"
SUMMARY_TXT = REPORT_DIR / "training_dataset_bias_analysis.txt"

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
                    raise ValueError(
                        f"Duplicate video filename found: {path.name}"
                    )

                index[key] = path

    return index


def get_video_metrics(path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        return None

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    cap.release()

    values = [width, height, fps, frame_count]

    if not all(np.isfinite(value) for value in values):
        return None

    if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        return None

    duration = frame_count / fps
    file_size_mb = path.stat().st_size / (1024 * 1024)
    bitrate = (path.stat().st_size * 8) / duration / 1000

    return {
        "width": int(width),
        "height": int(height),
        "resolution_pixels": int(width * height),
        "fps": float(fps),
        "duration_seconds": float(duration),
        "file_size_mb": float(file_size_mb),
        "estimated_bitrate_kbps": float(bitrate)
    }


def calculate_stats(rows, label, field):
    values = [
        row[field]
        for row in rows
        if row["label"] == label
    ]

    if not values:
        return None

    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values))
    }


def main():
    print("=" * 65)
    print("TRUTHLENS AI - TRAINING DATASET BIAS ANALYSIS")
    print("=" * 65)

    if not SPLIT_FILE.exists():
        print("[ERROR] Stratified split CSV not found.")
        return

    video_index = load_video_index()

    print("Indexed original videos:", len(video_index))

    rows = []
    missing = []
    invalid = []
    expected_counts = {"Real": 0, "Fake": 0}

    with open(SPLIT_FILE, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for item in reader:
            split = item["split"].strip().lower()

            if split != "train":
                continue

            label = normalize_label(item["label"])

            if label is None:
                print("[ERROR] Unknown label:", item["label"])
                return

            expected_counts[label] += 1

            video_id = Path(item["video_id"]).stem.lower()
            frame_folder = Path(item["frame_folder"]).name.lower()

            path = video_index.get(video_id)

            if path is None:
                path = video_index.get(frame_folder)

            if path is None:
                missing.append(item["video_id"])
                continue

            metrics = get_video_metrics(path)

            if metrics is None:
                invalid.append(path.name)
                continue

            rows.append({
                "video": path.name,
                "label": label,
                "split": split,
                **metrics
            })

    real_count = sum(row["label"] == "Real" for row in rows)
    fake_count = sum(row["label"] == "Fake" for row in rows)

    print("\nEXPECTED TRAINING VIDEOS")
    print("Real:", expected_counts["Real"])
    print("Fake:", expected_counts["Fake"])

    print("\nSUCCESSFULLY ANALYZED")
    print("Real:", real_count)
    print("Fake:", fake_count)
    print("Total:", len(rows))

    if missing or invalid:
        print("\n[ERROR] Incomplete analysis detected.")

        for name in missing:
            print("[MISSING VIDEO]", name)

        for name in invalid:
            print("[INVALID VIDEO]", name)

        print("\nNo final reports were generated.")
        return

    if real_count != expected_counts["Real"]:
        print("[ERROR] Real video count mismatch.")
        return

    if fake_count != expected_counts["Fake"]:
        print("[ERROR] Fake video count mismatch.")
        return

    fields = [
        "video",
        "label",
        "split",
        "width",
        "height",
        "resolution_pixels",
        "fps",
        "duration_seconds",
        "file_size_mb",
        "estimated_bitrate_kbps"
    ]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(DETAIL_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "TRUTHLENS AI - TRAINING DATASET BIAS ANALYSIS",
        "=" * 65,
        "",
        f"Total training videos analyzed: {len(rows)}",
        f"Real training videos: {real_count}",
        f"Fake training videos: {fake_count}",
        "",
        "REAL VS FAKE TRAINING COMPARISON",
        "-" * 65
    ]

    metrics_to_check = [
        ("width", "Average width", "pixels"),
        ("height", "Average height", "pixels"),
        ("resolution_pixels", "Average pixel resolution", "pixels"),
        ("fps", "Average FPS", "fps"),
        ("duration_seconds", "Average duration", "seconds"),
        ("file_size_mb", "Average file size", "MB"),
        ("estimated_bitrate_kbps", "Average estimated bitrate", "kbps")
    ]

    for field, title, unit in metrics_to_check:
        real_stats = calculate_stats(rows, "Real", field)
        fake_stats = calculate_stats(rows, "Fake", field)

        difference = fake_stats["mean"] - real_stats["mean"]

        lines.extend([
            "",
            title,
            f"  Real mean: {real_stats['mean']:.2f} {unit}",
            f"  Fake mean: {fake_stats['mean']:.2f} {unit}",
            f"  Real median: {real_stats['median']:.2f}",
            f"  Fake median: {fake_stats['median']:.2f}",
            f"  Real standard deviation: {real_stats['std']:.2f}",
            f"  Fake standard deviation: {fake_stats['std']:.2f}",
            f"  Mean difference (Fake - Real): {difference:.2f} {unit}"
        ])

    lines.extend([
        "",
        "IMPORTANT LIMITATIONS",
        "-" * 65,
        "This analysis describes the stratified training subset only.",
        "Differences may indicate potential dataset confounders.",
        "They do not prove that the model learned these features.",
        "This is a descriptive analysis, not a causal experiment.",
        "",
        "Duration is estimated from frame count divided by FPS.",
        "Estimated bitrate includes audio and container overhead.",
        "It is not a direct measurement of video-stream bitrate."
    ])

    SUMMARY_TXT.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "\n".join(lines))
    print("\nDetailed CSV saved:", DETAIL_CSV)
    print("Summary report saved:", SUMMARY_TXT)
    print("\nTraining dataset bias analysis completed successfully!")


if __name__ == "__main__":
    main()
