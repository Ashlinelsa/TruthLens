
import csv
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from visual_model.visual_classifier import TruthLensVisualClassifier


# ==========================================
# V2 CONFIGURATION
# ==========================================

CSV_PATH = PROJECT_ROOT / "reports" / "dataset_split_stratified.csv"

MODEL_PATH = (
    PROJECT_ROOT / "visual_model"
    / "pretrained_visual_model_stratified_v2.pth"
)

REPORT_PATH = (
    PROJECT_ROOT / "reports"
    / "validation_threshold_analysis_stratified_v2.csv"
)

BATCH_SIZE = 16
DEVICE = torch.device("cpu")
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
# VALIDATION DATASET
# ==========================================

class ValidationDataset(Dataset):

    def __init__(self):

        self.samples = []
        self.video_count = 0

        if not CSV_PATH.exists():
            raise FileNotFoundError(CSV_PATH)

        with open(
            CSV_PATH, "r", newline="", encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                if row["split"].strip().lower() != "val":
                    continue

                self.video_count += 1
                video_folder = Path(row["frame_folder"])

                if not video_folder.is_absolute():
                    video_folder = PROJECT_ROOT / video_folder

                label_value = row["label"].strip().lower()

                if label_value in ("0", "real"):
                    label = 0
                elif label_value in ("1", "fake"):
                    label = 1
                else:
                    raise ValueError(f"Invalid label: {label_value}")

                if not video_folder.exists():
                    print("[WARNING] Missing folder:", video_folder)
                    continue

                frames = sorted([
                    path for path in video_folder.iterdir()
                    if path.is_file()
                    and path.name.startswith(FRAME_PREFIX)
                    and path.suffix.lower() in (".jpg", ".jpeg", ".png")
                ])

                for frame_path in frames:
                    self.samples.append({
                        "path": frame_path,
                        "label": label,
                        "video_id": row["video_id"]
                    })

        print("\nV2 validation dataset inspection:")
        print("Validation videos in CSV:", self.video_count)
        print("Validation frames found:", len(self.samples))

        real_count = sum(s["label"] == 0 for s in self.samples)
        fake_count = sum(s["label"] == 1 for s in self.samples)

        print("Real validation frames:", real_count)
        print("Fake validation frames:", fake_count)

        if not self.samples:
            raise RuntimeError("No validation frames found.")

        if self.video_count != 30:
            print("[WARNING] Expected 30 validation videos.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        with Image.open(sample["path"]) as image:
            image = IMAGE_TRANSFORM(image.convert("RGB"))

        return image, sample["label"], sample["video_id"]


# ==========================================
# LOAD V2 MODEL
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = TruthLensVisualClassifier(num_classes=2)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# ==========================================
# VIDEO-LEVEL PREDICTIONS
# ==========================================

def collect_predictions(model, loader):

    video_probabilities = defaultdict(list)
    video_actual = {}

    with torch.no_grad():

        for images, labels, video_ids in loader:

            outputs = model(images.to(DEVICE))
            probabilities = F.softmax(outputs, dim=1)
            fake_probabilities = probabilities[:, 1]

            for index, video_id in enumerate(video_ids):

                video_probabilities[video_id].append(
                    float(fake_probabilities[index].item())
                )

                label = int(labels[index])

                if video_id in video_actual:
                    if video_actual[video_id] != label:
                        raise ValueError("Inconsistent video labels.")

                video_actual[video_id] = label

    results = []

    for video_id, probabilities in video_probabilities.items():

        results.append({
            "video_id": video_id,
            "actual": video_actual[video_id],
            "fake_probability": sum(probabilities) / len(probabilities),
            "frames": len(probabilities)
        })

    return results


# ==========================================
# THRESHOLD ANALYSIS
# ==========================================

def analyze_thresholds(video_results):

    actual = [item["actual"] for item in video_results]

    thresholds = [
        round(value / 100, 2)
        for value in range(20, 81, 5)
    ]

    rows = []

    print("\nV2 VALIDATION THRESHOLD ANALYSIS")
    print("=" * 75)

    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1-score':<12}"
    )

    print("-" * 75)

    for threshold in thresholds:

        predicted = [
            1 if item["fake_probability"] >= threshold else 0
            for item in video_results
        ]

        accuracy = accuracy_score(actual, predicted)
        precision = precision_score(actual, predicted, zero_division=0)
        recall = recall_score(actual, predicted, zero_division=0)
        f1 = f1_score(actual, predicted, zero_division=0)

        row = {
            "threshold": threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }

        rows.append(row)

        print(
            f"{threshold:<12.2f}"
            f"{accuracy:<12.4f}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
        )

    best = max(
        rows,
        key=lambda row: (
            row["f1_score"],
            -abs(row["threshold"] - 0.50)
        )
    )

    print("\nBEST V2 VALIDATION THRESHOLD")
    print("-" * 45)
    print(f"Threshold : {best['threshold']:.2f}")
    print(f"Accuracy  : {best['accuracy']:.4f}")
    print(f"Precision : {best['precision']:.4f}")
    print(f"Recall    : {best['recall']:.4f}")
    print(f"F1-score  : {best['f1_score']:.4f}")

    return rows


# ==========================================
# SAVE REPORT
# ==========================================

def save_report(rows):

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_PATH, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "f1_score"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nV2 report saved:", REPORT_PATH)


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("TruthLens AI - V2 Validation Threshold Analysis")
    print("=" * 60)

    dataset = ValidationDataset()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nValidation videos with frames:", len({
        sample["video_id"] for sample in dataset.samples
    }))

    print("\nLoading V2 checkpoint...")
    model = load_model()
    print("V2 model loaded successfully.")

    print("\nCollecting validation predictions...")
    video_results = collect_predictions(model, loader)

    print("Videos analyzed:", len(video_results))

    rows = analyze_thresholds(video_results)
    save_report(rows)

    print("\nV2 validation analysis completed.")
    print("No test videos were used.")


if __name__ == "__main__":
    main()

