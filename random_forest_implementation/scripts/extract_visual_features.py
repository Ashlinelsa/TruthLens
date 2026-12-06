
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_DIR / "random_forest_implementation" / "features"
DATASET_DIR = PROJECT_DIR / "datasets" / "CombinedDataset"
CHECKPOINT_PATH = (
    PROJECT_DIR
    / "visual_model"
    / "pretrained_visual_model_stratified_v3_b.pth"
)

sys.path.insert(0, str(PROJECT_DIR))

from visual_model.model_utils import load_model

DEVICE = "cpu"
FRAMES_PER_VIDEO = 10

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def load_feature_extractor():
    print("Loading trained ResNet18 checkpoint...")

    model = load_model(CHECKPOINT_PATH, device=DEVICE)

    # Remove the final classification layer.
    extractor = nn.Sequential(*list(model.model.children())[:-1])
    extractor.eval()

    return extractor


def extract_video_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return []

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        min(FRAMES_PER_VIDEO, total_frames),
        dtype=int
    )

    frames = []

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()

        if success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))

    cap.release()
    return frames


def extract_features_for_video(video_path, extractor):
    frames = extract_video_frames(video_path)

    if not frames:
        return None

    tensors = torch.stack([
        IMAGE_TRANSFORM(frame) for frame in frames
    ]).to(DEVICE)

    with torch.no_grad():
        features = extractor(tensors)
        features = features.flatten(start_dim=1)
        video_features = features.mean(dim=0)

    return video_features.cpu().numpy()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Visual checkpoint not found: {CHECKPOINT_PATH}"
        )

    extractor = load_feature_extractor()

    records = []
    failed_videos = []

    for class_name, label in [("Real", 0), ("Fake", 1)]:
        class_dir = DATASET_DIR / class_name

        video_paths = sorted([
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
        ])

        print(f"\n{class_name}: {len(video_paths)} videos")

        for video_path in tqdm(video_paths, desc=f"Processing {class_name}"):
            try:
                features = extract_features_for_video(
                    video_path,
                    extractor
                )

                if features is None:
                    failed_videos.append(str(video_path))
                    continue

                record = {
                    f"feature_{i}": float(value)
                    for i, value in enumerate(features)
                }

                record["video"] = str(video_path.relative_to(PROJECT_DIR))
                record["label"] = label

                records.append(record)

            except Exception as error:
                print(f"\nFailed: {video_path.name} - {error}")
                failed_videos.append(str(video_path))

    if not records:
        raise RuntimeError("No visual features were extracted.")

    dataframe = pd.DataFrame(records)

    output_path = OUTPUT_DIR / "visual_features.csv"
    dataframe.to_csv(output_path, index=False)

    failed_path = OUTPUT_DIR / "visual_extraction_failures.txt"
    failed_path.write_text("\n".join(failed_videos), encoding="utf-8")

    print("\nVisual feature extraction completed.")
    print("Videos processed:", len(dataframe))
    print("Failed videos:", len(failed_videos))
    print("Feature dimensions:", 512)
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()