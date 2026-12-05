
from pathlib import Path
import subprocess
import imageio_ffmpeg

# Main dataset directory
DATASET_DIR = Path("datasets/deepfake-video-9.6k")

# Original video folders
REAL_VIDEO_DIR = DATASET_DIR / "Real"
FAKE_VIDEO_DIR = DATASET_DIR / "Fake"

# Output folders for extracted audio
REAL_AUDIO_DIR = DATASET_DIR / "extracted_audio" / "real"
FAKE_AUDIO_DIR = DATASET_DIR / "extracted_audio" / "fake"

# Audio settings
SAMPLE_RATE = 16000
AUDIO_FORMAT = "wav"

# Locate FFmpeg executable
FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()

def extract_audio(video_path, output_folder):
    """
    Extract audio from a video and save it as a WAV file.
    Audio is converted to mono, 16 kHz.
    """

    # Create output folder if it does not exist
    output_folder.mkdir(parents=True, exist_ok=True)

    # Create output filename using original video name
    output_path = output_folder / f"{video_path.stem}.wav"

    # FFmpeg command to extract and convert audio
    command = [
        FFMPEG_PATH,
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        str(output_path)
    ]

    try:
        # Run FFmpeg
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True
        )

        if result.returncode != 0:
            print(f"[ERROR] Audio extraction failed: {video_path.name}")
            print(result.stderr[-500:])
            return False

        print(f"[SUCCESS] Audio extracted: {output_path.name}")
        return True

    except Exception as error:
        print(f"[ERROR] Could not process {video_path.name}: {error}")
        return False

def process_video_folder(video_folder, output_folder, label):
    """
    Extract audio from every MP4 video in a folder.
    """

    if not video_folder.exists():
        print(f"[WARNING] Folder not found: {video_folder}")
        return 0, 0

    video_files = list(video_folder.glob("*.mp4"))

    if not video_files:
        print(f"[INFO] No MP4 videos found in {video_folder}")
        return 0, 0

    output_folder.mkdir(parents=True, exist_ok=True)

    processed_videos = 0
    successful_extractions = 0

    print(f"\nProcessing {label} videos...")
    print(f"Videos found: {len(video_files)}")

    for index, video_path in enumerate(video_files, start=1):

        print(
            f"\n[{index}/{len(video_files)}] "
            f"Processing: {video_path.name}"
        )

        success = extract_audio(video_path, output_folder)

        processed_videos += 1

        if success:
            successful_extractions += 1

    return processed_videos, successful_extractions

def main():
    """
    Main function for TruthLens AI audio preprocessing.
    """

    print("=" * 50)
    print("       TruthLens AI - Audio Preprocessing")
    print("=" * 50)

    # Check whether the dataset folders contain videos
    real_videos = (
        list(REAL_VIDEO_DIR.glob("*.mp4"))
        if REAL_VIDEO_DIR.exists() else []
    )

    fake_videos = (
        list(FAKE_VIDEO_DIR.glob("*.mp4"))
        if FAKE_VIDEO_DIR.exists() else []
    )

    if not real_videos and not fake_videos:
        print("\n[INFO] No videos found.")
        print("Please download and organize the dataset first.")
        return

    # Process real videos
    real_processed, real_success = process_video_folder(
        REAL_VIDEO_DIR,
        REAL_AUDIO_DIR,
        "REAL"
    )

    # Process fake videos
    fake_processed, fake_success = process_video_folder(
        FAKE_VIDEO_DIR,
        FAKE_AUDIO_DIR,
        "FAKE"
    )

    # Display summary
    print("\n" + "=" * 50)
    print("           AUDIO PREPROCESSING SUMMARY")
    print("=" * 50)

    print(f"Real videos processed: {real_processed}")
    print(f"Fake videos processed: {fake_processed}")

    print(f"Real audio extracted: {real_success}")
    print(f"Fake audio extracted: {fake_success}")

    print(
        f"Total successful extractions: "
        f"{real_success + fake_success}"
    )

    print("\nAudio preprocessing completed!")
if __name__ == "__main__":
    main()