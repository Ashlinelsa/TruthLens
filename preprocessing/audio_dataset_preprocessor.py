
import csv
import subprocess
import sys
from pathlib import Path

import torch
import imageio_ffmpeg

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from audio_model.audio_feature_extractor import extract_mel_spectrogram


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

DATASET_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k"

REAL_DIR = DATASET_DIR / "Real"
FAKE_DIR = DATASET_DIR / "Fake"

SPLIT_CSV = PROJECT_DIR / "reports" / "dataset_split_stratified.csv"

OUTPUT_DIR = DATASET_DIR / "processed" / "audio"

MANIFEST_PATH = PROJECT_DIR / "reports" / "audio_dataset_manifest.csv"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()


# --------------------------------------------------
# FIND ORIGINAL VIDEO
# --------------------------------------------------

def find_video(video_id, label):

    video_id = str(video_id).strip()
    supplied_path = Path(video_id)

    if supplied_path.is_absolute() and supplied_path.is_file():
        return supplied_path

    folder = REAL_DIR if label == "real" else FAKE_DIR

    if supplied_path.suffix:

        candidate = folder / supplied_path.name

        if candidate.is_file():
            return candidate

    else:

        for extension in VIDEO_EXTENSIONS:

            candidate = folder / (video_id + extension)

            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"Could not find video: {video_id}"
    )


# --------------------------------------------------
# EXTRACT AUDIO USING FFMPEG
# --------------------------------------------------

def extract_audio(video_path, audio_path):

    command = [
        FFMPEG_PATH,
        "-y",
        "-loglevel", "error",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-t", "30",
        str(audio_path)
    ]

    try:

        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120
        )

        return (
            result.returncode == 0
            and audio_path.exists()
            and audio_path.stat().st_size > 0
        )

    except (subprocess.TimeoutExpired, OSError) as error:

        print("[ERROR] Audio extraction failed:", error)

        return False


# --------------------------------------------------
# PROCESS ONE VIDEO
# --------------------------------------------------

def process_video(video_path, output_file):

    # Create output folder before creating temporary audio.
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_audio = output_file.with_name(
        output_file.stem + "_temp.wav"
    )

    try:

        # Extract audio from video.
        if not extract_audio(video_path, temporary_audio):

            return "NO_USABLE_AUDIO"

        # Generate mel spectrogram.
        spectrogram = extract_mel_spectrogram(
            temporary_audio
        )

        if spectrogram is None:

            return "FEATURE_EXTRACTION_FAILED"

        # Convert to PyTorch tensor.
        features = torch.tensor(
            spectrogram,
            dtype=torch.float32
        ).unsqueeze(0)

        # Validate feature dimensions.
        if tuple(features.shape) != (1, 128, 128):

            print(
                "[ERROR] Invalid feature shape:",
                tuple(features.shape)
            )

            return "INVALID_FEATURE_SHAPE"

        # Save audio features.
        torch.save(
            features,
            output_file
        )

        return "SUCCESS"

    except Exception as error:

        print(
            "[ERROR]",
            video_path.name,
            error
        )

        return "PROCESSING_ERROR"

    finally:

        # Remove temporary WAV file.
        temporary_audio.unlink(missing_ok=True)


# --------------------------------------------------
# MAIN PREPROCESSING
# --------------------------------------------------

def main():

    print("=" * 60)
    print("TRUTHLENS AI - AUDIO DATASET PREPROCESSING")
    print("=" * 60)

    print("FFmpeg:", FFMPEG_PATH)
    print("Split CSV:", SPLIT_CSV)
    print("Output directory:", OUTPUT_DIR)

    # Check split file.
    if not SPLIT_CSV.exists():

        raise FileNotFoundError(
            f"Split CSV not found: {SPLIT_CSV}"
        )

    # Read video-level split.
    with open(
        SPLIT_CSV,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "video_id",
            "label",
            "split"
        }

        if not required.issubset(reader.fieldnames or []):

            raise ValueError(
                "CSV must contain video_id, label and split columns."
            )

        rows = list(reader)

    if len(rows) != 200:

        raise ValueError(
            f"Expected 200 videos, found {len(rows)}."
        )

    # Summary counters.
    summary = {
        split: {
            "real": 0,
            "fake": 0,
            "success": 0,
            "skipped": 0
        }
        for split in ("train", "val", "test")
    }

    manifest = []

    seen = set()

    # Process every video from the split CSV.
    for index, row in enumerate(rows, start=1):

        video_id = row["video_id"].strip()

        label_value = row["label"].strip().lower()

        split = row["split"].strip().lower()

        # Convert labels.
        if label_value in {"0", "real"}:

            label = "real"

        elif label_value in {"1", "fake"}:

            label = "fake"

        else:

            raise ValueError(
                f"Unknown label: {label_value}"
            )

        if split not in summary:

            raise ValueError(
                f"Unknown split: {split}"
            )

        # Locate original video.
        video_path = find_video(
            video_id,
            label
        )

        # Prevent duplicate video processing.
        key = str(video_path.resolve()).lower()

        if key in seen:

            raise ValueError(
                f"Duplicate video in split CSV: {video_path.name}"
            )

        seen.add(key)

        # Output structure:
        # processed/audio/train/real/
        # processed/audio/train/fake/
        # processed/audio/val/real/
        # processed/audio/val/fake/
        # processed/audio/test/real/
        # processed/audio/test/fake/

        output_file = (
            OUTPUT_DIR
            / split
            / label
            / (video_path.stem + ".pt")
        )

        summary[split][label] += 1

        print(
            f"\n[{index}/200] "
            f"{split.upper()} - {video_path.name}"
        )

        # Reuse existing feature files.
        if output_file.exists():

            status = "ALREADY_PROCESSED"

            print("[INFO] Existing feature file found.")

        else:

            status = process_video(
                video_path,
                output_file
            )

        if status in {"SUCCESS", "ALREADY_PROCESSED"}:

            summary[split]["success"] += 1

            print("[OK]", status)

        else:

            summary[split]["skipped"] += 1

            print("[SKIPPED]", status)

        manifest.append({
            "video_id": video_path.name,
            "label": label,
            "split": split,
            "feature_path": str(output_file),
            "status": status
        })

    # --------------------------------------------------
    # SAVE PROCESSING MANIFEST
    # --------------------------------------------------

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        MANIFEST_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video_id",
                "label",
                "split",
                "feature_path",
                "status"
            ]
        )

        writer.writeheader()

        writer.writerows(manifest)

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("AUDIO PREPROCESSING SUMMARY")
    print("=" * 60)

    for split, values in summary.items():

        print(f"\n{split.upper()}")

        print("Real videos:", values["real"])

        print("Fake videos:", values["fake"])

        print("Successful:", values["success"])

        print("Skipped:", values["skipped"])

    print("\nTotal videos:", len(rows))

    print("Output directory:", OUTPUT_DIR)

    print("Manifest:", MANIFEST_PATH)

    print("\nAudio preprocessing completed.")


if __name__ == "__main__":
    main()
