
import cv2
from pathlib import Path

# Main dataset directory
DATASET_DIR = Path("datasets/deepfake-video-9.6k")

# Original video folders
REAL_VIDEO_DIR = DATASET_DIR / "Real"
FAKE_VIDEO_DIR = DATASET_DIR / "Fake"

# Output folders for extracted frames
REAL_FRAMES_DIR = DATASET_DIR / "extracted_frames" / "real"
FAKE_FRAMES_DIR = DATASET_DIR / "extracted_frames" / "fake"

# Frame preprocessing settings
FRAME_INTERVAL = 30
IMAGE_SIZE = (224, 224)

def extract_frames(video_path, output_folder):
    """
    Extract frames from one video and save resized images.

    One frame is extracted every FRAME_INTERVAL frames.
    """

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path.name}")
        return 0

    frame_count = 0
    saved_count = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        # Extract one frame every 30 frames
        if frame_count % FRAME_INTERVAL == 0:

            # Resize frame to 224 x 224
            resized_frame = cv2.resize(frame, IMAGE_SIZE)

            # Create a unique filename
            frame_filename = (
                f"{video_path.stem}_frame_{frame_count:06d}.jpg"
            )

            output_path = output_folder / frame_filename

            # Save the extracted frame
            if cv2.imwrite(str(output_path), resized_frame):
                saved_count += 1
            else:
                print(f"[WARNING] Could not save: {frame_filename}")

        frame_count += 1

    cap.release()

    return saved_count

def process_video_folder(video_folder, output_folder, label):
    """
    Process all MP4 videos inside a given folder.
    """

    # Check whether the input folder exists
    if not video_folder.exists():
        print(f"[WARNING] Folder not found: {video_folder}")
        return 0, 0

    # Find all MP4 videos
    video_files = list(video_folder.glob("*.mp4"))

    if not video_files:
        print(f"[INFO] No MP4 videos found in {video_folder}")
        return 0, 0

    # Create output folder if needed
    output_folder.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    processed_videos = 0

    print(f"\nProcessing {label} videos...")
    print(f"Videos found: {len(video_files)}")

    for index, video_path in enumerate(video_files, start=1):

        print(
            f"[{index}/{len(video_files)}] "
            f"Processing: {video_path.name}"
        )

        try:
            frames_saved = extract_frames(video_path, output_folder)

            total_frames += frames_saved
            processed_videos += 1

            print(f"Frames extracted: {frames_saved}")

        except Exception as error:
            print(f"[ERROR] Failed to process {video_path.name}: {error}")

    return processed_videos, total_frames

def main():
    """
    Main function to run TruthLens AI video preprocessing.
    """

    print("=" * 50)
    print("       TruthLens AI - Video Preprocessing")
    print("=" * 50)

    # Check whether the dataset folders contain videos
    real_videos = list(REAL_VIDEO_DIR.glob("*.mp4")) if REAL_VIDEO_DIR.exists() else []
    fake_videos = list(FAKE_VIDEO_DIR.glob("*.mp4")) if FAKE_VIDEO_DIR.exists() else []

    if not real_videos and not fake_videos:
        print("\n[INFO] No videos found.")
        print("Please download and organize the dataset first.")
        return

    # Process real videos
    real_processed, real_frames = process_video_folder(
        REAL_VIDEO_DIR,
        REAL_FRAMES_DIR,
        "REAL"
    )

    # Process fake videos
    fake_processed, fake_frames = process_video_folder(
        FAKE_VIDEO_DIR,
        FAKE_FRAMES_DIR,
        "FAKE"
    )

    # Display final summary
    print("\n" + "=" * 50)
    print("           PREPROCESSING SUMMARY")
    print("=" * 50)

    print(f"Real videos processed: {real_processed}")
    print(f"Fake videos processed: {fake_processed}")

    print(f"Real frames extracted: {real_frames}")
    print(f"Fake frames extracted: {fake_frames}")

    print(f"Total videos processed: {real_processed + fake_processed}")
    print(f"Total frames extracted: {real_frames + fake_frames}")

    print("\nVideo preprocessing completed!")
if __name__ == "__main__":
    main()