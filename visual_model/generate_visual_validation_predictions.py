
import csv
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from visual_model.model_utils import load_model


# ==========================================
# CONFIGURATION
# ==========================================

CSV_PATH = (
    PROJECT_ROOT / "reports"
    / "dataset_split_stratified.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "visual_model"
    / "pretrained_visual_model_stratified_v2.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "reports"
    / "visual_validation_predictions_stratified_v2.csv"
)

DEVICE = torch.device("cpu")
BATCH_SIZE = 8
FRAME_PREFIX = "dataset_frame_"

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# LOAD VALIDATION VIDEOS
# ==========================================

def load_validation_groups():

    groups = []

    with open(
        CSV_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "video_id", "label", "split", "frame_folder"
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Dataset split CSV has missing columns.")

        for row in reader:

            if row["split"].strip().lower() != "val":
                continue

            label_name = row["label"].strip().lower()

            if label_name in ("0", "real"):
                label = 0
            elif label_name in ("1", "fake"):
                label = 1
            else:
                raise ValueError(
                    f"Invalid label for {row['video_id']}"
                )

            folder = Path(row["frame_folder"])

            if not folder.is_absolute():
                folder = PROJECT_ROOT / folder

            groups.append({
                "video_id": row["video_id"],
                "label": label,
                "folder": folder
            })

    return groups


# ==========================================
# VALIDATION DATASET
# ==========================================

class ValidationDataset(Dataset):

    def __init__(self, groups):

        self.samples = []
        self.video_ids_with_frames = set()

        for group in groups:

            folder = group["folder"]

            if not folder.exists():
                raise FileNotFoundError(
                    f"Missing frame folder: {folder}"
                )

            images = sorted([
                path for path in folder.iterdir()
                if (
                    path.is_file()
                    and path.name.startswith(FRAME_PREFIX)
                    and path.suffix.lower() in (
                        ".jpg", ".jpeg", ".png"
                    )
                )
            ])

            if not images:
                raise RuntimeError(
                    f"No frames found for {group['video_id']}"
                )

            self.video_ids_with_frames.add(group["video_id"])

            for image_path in images:
                self.samples.append((
                    image_path,
                    group["label"],
                    group["video_id"]
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label, video_id = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = IMAGE_TRANSFORM(image)

        return (
            image,
            torch.tensor(label, dtype=torch.long),
            video_id
        )


# ==========================================
# GENERATE VALIDATION PREDICTIONS
# ==========================================

def main():

    print("=" * 60)
    print("TruthLens AI - Visual Validation Predictions")
    print("=" * 60)

    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    groups = load_validation_groups()

    if not groups:
        raise RuntimeError("No validation videos found.")

    real_count = sum(g["label"] == 0 for g in groups)
    fake_count = sum(g["label"] == 1 for g in groups)

    print("Validation videos:", len(groups))
    print("Real videos:", real_count)
    print("Fake videos:", fake_count)

    dataset = ValidationDataset(groups)

    if len(dataset.video_ids_with_frames) != len(groups):
        raise RuntimeError(
            "Some validation videos have no usable frames."
        )

    print("Validation frames:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nLoading visual model...")

    model = load_model(MODEL_PATH, DEVICE)
    model.eval()

    print("Model loaded successfully.")
    print("\nGenerating validation predictions...")

    video_probabilities = defaultdict(list)
    video_actual = {}

    with torch.no_grad():

        for images, labels, video_ids in loader:

            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            fake_probabilities = probabilities[:, 1]

            for index, video_id in enumerate(video_ids):

                probability = float(
                    fake_probabilities[index].item()
                )

                label = int(labels[index].item())

                video_probabilities[video_id].append(
                    probability
                )

                if video_id in video_actual:
                    if video_actual[video_id] != label:
                        raise ValueError(
                            f"Inconsistent labels: {video_id}"
                        )

                video_actual[video_id] = label

    # ======================================
    # SAVE VIDEO-LEVEL PREDICTIONS
    # ======================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video_id",
                "actual_label",
                "fake_probability",
                "frames_analyzed"
            ]
        )

        writer.writeheader()

        for video_id in sorted(video_probabilities):

            values = video_probabilities[video_id]
            average_probability = sum(values) / len(values)

            writer.writerow({
                "video_id": video_id,
                "actual_label": video_actual[video_id],
                "fake_probability": round(
                    average_probability, 6
                ),
                "frames_analyzed": len(values)
            })

    print("\nVALIDATION PREDICTIONS COMPLETED")
    print("Videos evaluated:", len(video_probabilities))
    print("Predictions saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
