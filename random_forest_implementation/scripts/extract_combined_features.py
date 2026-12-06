
import sys
import random
from pathlib import Path
import subprocess
import imageio_ffmpeg
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_DIR / "datasets" / "CombinedDataset"

OUTPUT_DIR = (
    PROJECT_DIR
    / "random_forest_implementation"
    / "features"
)

VISUAL_CSV = OUTPUT_DIR / "visual_features.csv"
AUDIO_CSV = OUTPUT_DIR / "audio_features.csv"

CHECKPOINT_PATH = (
    PROJECT_DIR
    / "visual_model"
    / "pretrained_visual_model_stratified_v3_b.pth"
)

DEVICE = "cpu"

REAL_COUNT = 2000
FAKE_COUNT = 2000

AUDIO_PER_CLASS = 500

FRAMES_PER_VIDEO = 10
SAVE_EVERY = 25

RANDOM_SEED = 42

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}

sys.path.insert(0, str(PROJECT_DIR))

from visual_model.model_utils import load_model
from audio_model.audio_feature_extractor import (
    extract_audio_features
)

# --------------------------------------------------
# IMAGE TRANSFORMATION
# --------------------------------------------------

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# LOAD VISUAL FEATURE EXTRACTOR
# --------------------------------------------------

def load_visual_extractor():

    print("\nLoading existing ResNet18 checkpoint...")

    model = load_model(
        CHECKPOINT_PATH,
        device=DEVICE
    )

    extractor = nn.Sequential(
        *list(model.model.children())[:-1]
    )

    extractor.eval()

    return extractor


# --------------------------------------------------
# SELECT BALANCED DATASET
# --------------------------------------------------

def select_videos():

    selected = {}

    for class_name, count in [
        ("Real", REAL_COUNT),
        ("Fake", FAKE_COUNT)
    ]:

        folder = DATASET_DIR / class_name

        videos = sorted([
            path for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
        ])

        if len(videos) < count:
            raise ValueError(
                f"Not enough {class_name} videos. "
                f"Found {len(videos)}, need {count}."
            )

        rng = random.Random(
            RANDOM_SEED + (0 if class_name == "Real" else 1)
        )

        selected[class_name] = rng.sample(
            videos,
            count
        )

        print(
            f"{class_name}: "
            f"{len(selected[class_name])} selected"
        )

    return selected


# --------------------------------------------------
# EXTRACT VIDEO FRAMES
# --------------------------------------------------

def extract_video_frames(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return []

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        return []

    indices = np.linspace(
        0,
        total_frames - 1,
        min(FRAMES_PER_VIDEO, total_frames),
        dtype=int
    )

    frames = []

    for index in indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(index)
        )

        success, frame = cap.read()

        if success:

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frames.append(
                Image.fromarray(frame)
            )

    cap.release()

    return frames


# --------------------------------------------------
# VISUAL FEATURES
# --------------------------------------------------

def extract_visual_features(video_path, extractor):

    frames = extract_video_frames(video_path)

    if not frames:
        return None

    tensors = torch.stack([
        IMAGE_TRANSFORM(frame)
        for frame in frames
    ]).to(DEVICE)

    with torch.no_grad():

        features = extractor(tensors)

        features = features.flatten(start_dim=1)

        video_features = features.mean(dim=0)

    return video_features.cpu().numpy()


# --------------------------------------------------
# SAVE CHECKPOINT
# --------------------------------------------------

def save_records(records, output_path):

    if not records:
        return

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(
        output_path,
        mode="a",
        header=not output_path.exists(),
        index=False
    )

    records.clear()


# --------------------------------------------------
# LOAD ALREADY PROCESSED VIDEOS
# --------------------------------------------------

def get_processed_videos(csv_path):

    if not csv_path.exists():
        return set()

    dataframe = pd.read_csv(csv_path)

    if "video" not in dataframe.columns:
        return set()

    return set(dataframe["video"].astype(str))

def extract_audio_features_from_video(video_path):
    temp_path = OUTPUT_DIR / "_temporary_audio.wav"

    try:
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            str(temp_path)
        ]

        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True
        )

        return extract_audio_features(temp_path)

    finally:
        if temp_path.exists():
            temp_path.unlink()
# --------------------------------------------------
# MAIN EXTRACTION
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    selected = select_videos()

    visual_done = get_processed_videos(
        VISUAL_CSV
    )

    audio_done = get_processed_videos(
        AUDIO_CSV
    )

    print("\nAlready completed:")
    print("Visual:", len(visual_done))
    print("Audio:", len(audio_done))

    extractor = load_visual_extractor()

    visual_records = []
    audio_records = []

    visual_failures = []
    audio_failures = []

    for class_name, label in [
        ("Real", 0),
        ("Fake", 1)
    ]:

        videos = selected[class_name]

        audio_videos = set(
            str(path.relative_to(PROJECT_DIR))
            for path in videos[:AUDIO_PER_CLASS]
        )

        print(f"\nProcessing {class_name} videos...")

        for video_path in tqdm(
            videos,
            desc=f"{class_name} extraction"
        ):

            relative_path = str(
                video_path.relative_to(PROJECT_DIR)
            )

            # --------------------------------------
            # VISUAL EXTRACTION
            # --------------------------------------

            if relative_path not in visual_done:

                try:

                    features = extract_visual_features(
                        video_path,
                        extractor
                    )

                    if features is None:
                        visual_failures.append(relative_path)

                    else:

                        record = {
                            f"feature_{i}": float(value)
                            for i, value in enumerate(features)
                        }

                        record["video"] = relative_path
                        record["label"] = label

                        visual_records.append(record)

                        visual_done.add(relative_path)

                except Exception as error:

                    print(
                        f"\nVisual error: "
                        f"{video_path.name}: {error}"
                    )

                    visual_failures.append(relative_path)

            # --------------------------------------
            # AUDIO EXTRACTION
            # --------------------------------------

            if (
                relative_path in audio_videos
                and relative_path not in audio_done
            ):

                try:

                    features = extract_audio_features_from_video(
                     video_path
                   )

                    if features is None:
                        audio_failures.append(relative_path)

                    else:

                        record = {
                            "duration": features["duration"],
                            "sample_rate": features["sample_rate"],
                            "rms_energy": features["rms_energy"],
                            "zero_crossing_rate":
                                features["zero_crossing_rate"],
                            "spectral_centroid":
                                features["spectral_centroid"]
                        }

                        for i, value in enumerate(
                            features["mfcc"]
                        ):
                            record[f"mfcc_{i + 1}"] = float(value)

                        record["video"] = relative_path
                        record["label"] = label

                        audio_records.append(record)

                        audio_done.add(relative_path)

                except Exception as error:

                    print(
                        f"\nAudio error: "
                        f"{video_path.name}: {error}"
                    )

                    audio_failures.append(relative_path)

            # --------------------------------------
            # SAVE CHECKPOINTS
            # --------------------------------------

            if len(visual_records) >= SAVE_EVERY:

                save_records(
                    visual_records,
                    VISUAL_CSV
                )

                print("\nVisual checkpoint saved.")

            if len(audio_records) >= SAVE_EVERY:

                save_records(
                    audio_records,
                    AUDIO_CSV
                )

                print("\nAudio checkpoint saved.")

        # Save remaining records after each class
        save_records(visual_records, VISUAL_CSV)
        save_records(audio_records, AUDIO_CSV)

    # Final save
    save_records(visual_records, VISUAL_CSV)
    save_records(audio_records, AUDIO_CSV)

    # Save failures
    (
        OUTPUT_DIR / "visual_failures.txt"
    ).write_text(
        "\n".join(visual_failures),
        encoding="utf-8"
    )

    (
        OUTPUT_DIR / "audio_failures.txt"
    ).write_text(
        "\n".join(audio_failures),
        encoding="utf-8"
    )

    print("\n================================")
    print("FEATURE EXTRACTION FINISHED")
    print("================================")

    print("Visual completed:", len(visual_done))
    print("Audio completed:", len(audio_done))

    print("Visual failures:", len(visual_failures))
    print("Audio failures:", len(audio_failures))

    print("\nVisual CSV:", VISUAL_CSV)
    print("Audio CSV:", AUDIO_CSV)


if __name__ == "__main__":
    main()
