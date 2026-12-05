
from pathlib import Path
import cv2
import subprocess
import imageio_ffmpeg

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path("datasets/deepfake-video-9.6k")

REAL_DIR = DATASET_DIR / "Real"
FAKE_DIR = DATASET_DIR / "Fake"

REPORT_DIR = Path("reports")
REPORT_PATH = REPORT_DIR / "dataset_analysis.txt"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


# ==========================================
# VIDEO FILE COLLECTION
# ==========================================

def get_videos(folder):
    if not folder.exists():
        return []

    return [
        file for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in VIDEO_EXTENSIONS
    ]


def count_videos(folder):
    return len(get_videos(folder))


# ==========================================
# VIDEO METADATA INSPECTION
# ==========================================

def inspect_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None

    metadata = {
        "filename": video_path.name,
        "duration": 0,
        "fps": 0,
        "width": 0,
        "height": 0,
        "frames": 0
    }

    metadata["frames"] = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )
    metadata["fps"] = cap.get(cv2.CAP_PROP_FPS)
    metadata["width"] = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )
    metadata["height"] = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if metadata["fps"] > 0:
        metadata["duration"] = (
            metadata["frames"] / metadata["fps"]
        )

    cap.release()

    return metadata


# ==========================================
# CORRUPTED VIDEO DETECTION
# ==========================================

def check_corrupted_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return True

    success, frame = cap.read()
    cap.release()

    return not success or frame is None


def count_corrupted_videos(videos):
    corrupted_count = 0

    for index, video in enumerate(videos, start=1):
        if check_corrupted_video(video):
            corrupted_count += 1

        if index % 100 == 0 or index == len(videos):
            print(
                f"  Checked {index}/{len(videos)} videos",
                end="\r"
            )

    if videos:
        print()

    return corrupted_count


# ==========================================
# AUDIO TRACK DETECTION
# ==========================================

def check_audio_track(video_path):
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg_path,
        "-v", "error",
        "-i", str(video_path),
        "-map", "0:a:0",
        "-frames:a", "1",
        "-f", "null",
        "-"
    ]

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60
        )

        return result.returncode == 0

    except (subprocess.TimeoutExpired, OSError):
        return False


def count_audio_videos(videos):
    audio_count = 0

    for index, video in enumerate(videos, start=1):
        if check_audio_track(video):
            audio_count += 1

        if index % 100 == 0 or index == len(videos):
            print(
                f"  Checked {index}/{len(videos)} videos",
                end="\r"
            )

    if videos:
        print()

    return audio_count


# ==========================================
# REPORT GENERATION
# ==========================================

def generate_report(results):

    REPORT_DIR.mkdir(exist_ok=True)

    report_content = f"""
==================================================
       TruthLens AI - Dataset Analysis Report
==================================================

Dataset Location: {DATASET_DIR}

DATASET STATISTICS
--------------------------------------------------
Real videos : {results['real_count']}
Fake videos : {results['fake_count']}
Total videos: {results['total_count']}

VIDEO METADATA INSPECTION
--------------------------------------------------
{results['metadata_text']}

CORRUPTED VIDEO CHECK
--------------------------------------------------
Real corrupted videos: {results['real_corrupted']}
Fake corrupted videos: {results['fake_corrupted']}

AUDIO TRACK DETECTION
--------------------------------------------------
Real videos with audio: {results['real_audio']}
Real videos without audio: {results['real_count'] - results['real_audio']}

Fake videos with audio: {results['fake_audio']}
Fake videos without audio: {results['fake_count'] - results['fake_audio']}

FOLDER STATUS
--------------------------------------------------
Dataset folder exists: {DATASET_DIR.exists()}
Real folder exists   : {REAL_DIR.exists()}
Fake folder exists   : {FAKE_DIR.exists()}

NOTES
--------------------------------------------------
Corrupted-video detection checks whether OpenCV can
open a video and read its first frame. It does not
guarantee that the entire video is undamaged.

Audio detection checks for a readable audio stream.
A failed audio check can also indicate a processing
or decoding error.

==================================================
              END OF REPORT
==================================================
"""

    REPORT_PATH.write_text(
        report_content,
        encoding="utf-8"
    )

    print(f"\nReport saved to: {REPORT_PATH}")


# ==========================================
# MAIN DATASET ANALYSIS
# ==========================================

def analyze_dataset():

    print("=" * 50)
    print("       TruthLens AI - Dataset Analysis")
    print("=" * 50)

    print("\nChecking dataset folders...")

    print(f"\nDataset folder exists: {DATASET_DIR.exists()}")
    print(f"Real folder exists   : {REAL_DIR.exists()}")
    print(f"Fake folder exists   : {FAKE_DIR.exists()}")

    # Collect videos
    real_videos = get_videos(REAL_DIR)
    fake_videos = get_videos(FAKE_DIR)

    real_count = len(real_videos)
    fake_count = len(fake_videos)

    total_count = real_count + fake_count

    print("\nDataset Statistics")
    print("-" * 30)
    print(f"Real videos : {real_count}")
    print(f"Fake videos : {fake_count}")
    print(f"Total videos: {total_count}")

    # Metadata inspection
    print("\nVideo Metadata Inspection")
    print("-" * 30)

    metadata_lines = []

    for category, videos in [
        ("Real", real_videos),
        ("Fake", fake_videos)
    ]:

        if videos:
            metadata = inspect_video(videos[0])

            if metadata:
                details = (
                    f"\n{category} sample video: "
                    f"{metadata['filename']}\n"
                    f"Duration: {metadata['duration']:.2f} seconds\n"
                    f"FPS: {metadata['fps']:.2f}\n"
                    f"Resolution: {metadata['width']} x "
                    f"{metadata['height']}\n"
                    f"Frames: {metadata['frames']}"
                )

                print(details)
                metadata_lines.append(details)

            else:
                print(f"\nCould not inspect {category} sample video.")
                metadata_lines.append(
                    f"\n{category}: Sample video could not be opened."
                )

        else:
            print(f"\nNo {category} videos available.")

    metadata_text = (
        "\n".join(metadata_lines)
        if metadata_lines
        else "No videos available for metadata inspection."
    )

    # Corrupted-video check
    print("\nCorrupted Video Check")
    print("-" * 30)

    print("\nChecking Real videos...")
    real_corrupted = count_corrupted_videos(real_videos)

    print("Checking Fake videos...")
    fake_corrupted = count_corrupted_videos(fake_videos)

    print(f"Real corrupted videos: {real_corrupted}")
    print(f"Fake corrupted videos: {fake_corrupted}")

    # Audio detection
    print("\nAudio Track Detection")
    print("-" * 30)

    print("\nChecking Real videos...")
    real_audio = count_audio_videos(real_videos)

    print("Checking Fake videos...")
    fake_audio = count_audio_videos(fake_videos)

    print(f"Real videos with audio: {real_audio}")
    print(f"Real videos without audio: {real_count - real_audio}")

    print(f"Fake videos with audio: {fake_audio}")
    print(f"Fake videos without audio: {fake_count - fake_audio}")

    # Prepare results
    results = {
        "real_count": real_count,
        "fake_count": fake_count,
        "total_count": total_count,
        "real_corrupted": real_corrupted,
        "fake_corrupted": fake_corrupted,
        "real_audio": real_audio,
        "fake_audio": fake_audio,
        "metadata_text": metadata_text
    }

    # Generate report
    generate_report(results)

    print("\nDataset analysis completed successfully.")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    analyze_dataset()
