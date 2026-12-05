
import cv2
import random
import shutil
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k"

REAL_DIR = DATASET_DIR / "Real"
FAKE_DIR = DATASET_DIR / "Fake"

OUTPUT_REAL = DATASET_DIR / "extracted_frames" / "real"
OUTPUT_FAKE = DATASET_DIR / "extracted_frames" / "fake"

SAMPLES_PER_CLASS = 100
FRAMES_PER_VIDEO = 5
IMAGE_SIZE = (224, 224)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
RANDOM_SEED = 42


# ==========================================
# FRAME EXTRACTION
# ==========================================

def extract_sample_frames(video_path, output_folder):

    video_path = Path(video_path)
    output_folder = Path(output_folder)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path.name}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        print(f"[ERROR] Invalid video: {video_path.name}")
        return 0

    frame_count = min(FRAMES_PER_VIDEO, total_frames)

    indices = [
        round(i * (total_frames - 1) / max(1, frame_count - 1))
        for i in range(frame_count)
    ]

    output_folder.mkdir(parents=True, exist_ok=True)

    saved = 0

    try:
        for number, frame_index in enumerate(indices, start=1):

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = cap.read()

            if not success:
                print(
                    f"[WARNING] Could not read frame "
                    f"{frame_index} from {video_path.name}"
                )
                continue

            frame = cv2.resize(frame, IMAGE_SIZE)

            output_path = (
                output_folder / f"dataset_frame_{number:02d}.jpg"
            )

            if cv2.imwrite(str(output_path), frame):
                saved += 1

    finally:
        cap.release()

    return saved


# ==========================================
# CATEGORY PROCESSING
# ==========================================

def process_category(input_folder, output_folder, label, rng):

    videos = [
        path for path in input_folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    videos.sort()

    if len(videos) < SAMPLES_PER_CLASS:
        print(f"[ERROR] Not enough {label} videos.")
        print(f"Available: {len(videos)}")
        print(f"Required: {SAMPLES_PER_CLASS}")

        return 0, 0

    selected = rng.sample(videos, SAMPLES_PER_CLASS)

    total_frames = 0
    successful_videos = 0

    print(f"\nProcessing {label} videos: {len(selected)}")
    print("-" * 50)

    for index, video in enumerate(selected, start=1):

        video_output = output_folder / video.stem

        count = extract_sample_frames(
            video,
            video_output
        )

        total_frames += count

        if count == FRAMES_PER_VIDEO:
            successful_videos += 1

        print(
            f"[{index}/{SAMPLES_PER_CLASS}] "
            f"{video.name}: {count} frames"
        )

    return successful_videos, total_frames


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 55)
    print("TruthLens AI - Controlled Frame Extraction")
    print("=" * 55)

    # Check dataset folders.

    if not REAL_DIR.exists() or not FAKE_DIR.exists():

        print("[ERROR] Dataset folders not found.")
        print("Expected folders:")
        print(REAL_DIR)
        print(FAKE_DIR)

        return

    # Check available videos before deleting old extracted frames.

    real_count = sum(
        1 for p in REAL_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    fake_count = sum(
        1 for p in FAKE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    print(f"\nAvailable real videos: {real_count}")
    print(f"Available fake videos: {fake_count}")

    if real_count < SAMPLES_PER_CLASS or fake_count < SAMPLES_PER_CLASS:

        print("\n[ERROR] Insufficient videos for extraction.")
        print(f"Required: {SAMPLES_PER_CLASS} per class.")
        print("Existing extracted frames have been preserved.")

        return

    # Clear only dataset-frame folders.
    # Application upload frames are stored elsewhere.

    print("\nCleaning previous dataset frames...")

    for folder in [OUTPUT_REAL, OUTPUT_FAKE]:

        if folder.exists():
            shutil.rmtree(folder)

        folder.mkdir(parents=True, exist_ok=True)

    print("[INFO] Previous dataset frames cleared.")

    # Use independent deterministic random generators.

    real_rng = random.Random(RANDOM_SEED)
    fake_rng = random.Random(RANDOM_SEED)

    # Process real videos.

    real_videos, real_frames = process_category(
        REAL_DIR,
        OUTPUT_REAL,
        "REAL",
        real_rng
    )

    # Process fake videos.

    fake_videos, fake_frames = process_category(
        FAKE_DIR,
        OUTPUT_FAKE,
        "FAKE",
        fake_rng
    )

    # Final summary.

    print("\n" + "=" * 55)
    print("EXTRACTION SUMMARY")
    print("=" * 55)

    print(f"Real videos with all frames: {real_videos}")
    print(f"Fake videos with all frames: {fake_videos}")

    print(f"Real frames extracted: {real_frames}")
    print(f"Fake frames extracted: {fake_frames}")

    print(f"Total frames extracted: {real_frames + fake_frames}")

    print(
        f"Expected maximum frames: "
        f"{SAMPLES_PER_CLASS * 2 * FRAMES_PER_VIDEO}"
    )

    print("\nFrame extraction completed.")


if __name__ == "__main__":
    main()
