
import sys
import subprocess
from pathlib import Path

import librosa
import numpy as np
import torch


# Project configuration
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k"

REAL_DIR = DATASET_DIR / "Real"
FAKE_DIR = DATASET_DIR / "Fake"

OUTPUT_REAL = DATASET_DIR / "processed" / "real"
OUTPUT_FAKE = DATASET_DIR / "processed" / "fake"

SAMPLE_RATE = 16000
N_MELS = 128
MAX_DURATION = 5

FFMPEG_PATH = (
    Path(sys.prefix)
    / "Lib"
    / "site-packages"
    / "imageio_ffmpeg"
    / "binaries"
    / "ffmpeg-win-x86_64-v9.0.2.exe"
)


def extract_audio(video_path, output_path):

    command = [
        str(FFMPEG_PATH),
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-t", str(MAX_DURATION),
        "-acodec", "pcm_s16le",
        str(output_path)
    ]

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=60
        )

        return result.returncode == 0 and output_path.exists()

    except (subprocess.TimeoutExpired, OSError):
        return False


def create_mel_spectrogram(audio_path):

    try:
        audio, sr = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            mono=True,
            duration=MAX_DURATION
        )

        if len(audio) == 0:
            return None

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_mels=N_MELS,
            n_fft=1024,
            hop_length=256
        )

        mel_db = librosa.power_to_db(
            mel,
            ref=np.max
        )

        mel_db = np.clip(mel_db, -80, 0)
        mel_db = (mel_db + 80) / 80

        # Resize to fixed 128 x 128 dimensions
        mel_tensor = torch.tensor(
            mel_db,
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)

        mel_tensor = torch.nn.functional.interpolate(
            mel_tensor,
            size=(128, 128),
            mode="bilinear",
            align_corners=False
        )

        return mel_tensor.squeeze(0)

    except Exception as error:
        print("[WARNING] Audio processing failed:", error)
        return None


def process_category(input_dir, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    videos = list(input_dir.glob("*.mp4"))

    if not videos:
        print("[INFO] No videos found in", input_dir)
        return

    print("\nProcessing:", input_dir.name)

    successful = 0
    failed = 0

    for index, video_path in enumerate(videos, start=1):

        audio_path = output_dir / f"{video_path.stem}.wav"
        feature_path = output_dir / f"{video_path.stem}.pt"

        if feature_path.exists():
            successful += 1
            continue

        if not extract_audio(video_path, audio_path):
            failed += 1
            continue

        features = create_mel_spectrogram(audio_path)

        if features is not None:
            torch.save(features, feature_path)
            successful += 1
        else:
            failed += 1

        audio_path.unlink(missing_ok=True)

        if index % 50 == 0:
            print(
                f"Processed {index}/{len(videos)} videos"
            )

    print("Successful:", successful)
    print("Failed:", failed)


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Audio Preprocessing")
    print("=" * 50)

    if not FFMPEG_PATH.exists():
        print("[ERROR] FFmpeg executable not found:")
        print(FFMPEG_PATH)

    else:
        process_category(REAL_DIR, OUTPUT_REAL)
        process_category(FAKE_DIR, OUTPUT_FAKE)

    print("\nAudio preprocessing completed.")
