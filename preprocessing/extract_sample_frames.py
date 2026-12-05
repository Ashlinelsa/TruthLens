
from pathlib import Path
import sys

# Add preprocessing folder to Python import path
PREPROCESSING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PREPROCESSING_DIR))

from frame_extractor import extract_upload_frames

# Dataset configuration
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k"
OUTPUT_DIR = DATASET_DIR / "extracted_frames"

MAX_FRAMES = 5
CATEGORIES = ["Real", "Fake"]


def process_category(category):
    input_dir = DATASET_DIR / category
    output_category = OUTPUT_DIR / category.lower()

    output_category.mkdir(parents=True, exist_ok=True)

    videos = sorted(input_dir.glob("*.mp4"))

    print(f"\nProcessing {category} videos")
    print("-" * 40)
    print("Videos found:", len(videos))

    processed = 0
    failed = 0
    extracted = 0

    for index, video in enumerate(videos, start=1):
        video_output = output_category / video.stem
        video_output.mkdir(parents=True, exist_ok=True)

        try:
            frames = extract_upload_frames(
                video,
                video_output,
                max_frames=MAX_FRAMES
            )

            extracted += len(frames)
            processed += 1

        except Exception as error:
            failed += 1
            print(f"[WARNING] {video.name}: {error}")

        if index % 25 == 0 or index == len(videos):
            print(
                f"Progress: {index}/{len(videos)} | "
                f"Successful: {processed} | Failed: {failed}"
            )

    print(f"\n{category} summary:")
    print("Successfully processed:", processed)
    print("Failed videos:", failed)
    print("Frames extracted:", extracted)

    return processed, failed, extracted


def main():
    print("=" * 50)
    print("TRUTHLENS AI - SAMPLE FRAME EXTRACTION")
    print("=" * 50)

    total_processed = 0
    total_failed = 0
    total_frames = 0

    for category in CATEGORIES:
        processed, failed, frames = process_category(category)

        total_processed += processed
        total_failed += failed
        total_frames += frames

    print("\n" + "=" * 50)
    print("FINAL EXTRACTION REPORT")
    print("=" * 50)

    print("Videos processed:", total_processed)
    print("Failed videos:", total_failed)
    print("Frames extracted:", total_frames)

    print("\nFrame output directory:", OUTPUT_DIR)
    print("\nFrame extraction completed!")


if __name__ == "__main__":
    main()
