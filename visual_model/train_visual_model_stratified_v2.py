
import csv
import sys
import json
import random
import copy
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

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
from visual_model.model_utils import save_model


# ==========================================
# CONFIGURATION - V2 EXPERIMENT
# ==========================================

CSV_PATH = (
    PROJECT_ROOT / "reports" / "dataset_split_stratified.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "visual_model"
    / "pretrained_visual_model_stratified_v2.pth"
)

HISTORY_PATH = (
    PROJECT_ROOT / "reports"
    / "pretrained_visual_training_history_stratified_v2.json"
)

BATCH_SIZE = 8
MAX_EPOCHS = 15
LEARNING_RATE = 0.001

PATIENCE = 4
MIN_DELTA = 0.001

RANDOM_SEED = 42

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
# REPRODUCIBILITY
# ==========================================

def set_random_seeds():

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("Random seed:", RANDOM_SEED)


# ==========================================
# LOAD VIDEO SPLIT
# ==========================================

def load_video_groups():

    groups = {
        "train": [],
        "validation": [],
        "test": []
    }

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset split CSV not found: {CSV_PATH}"
        )

    with open(
        CSV_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "video_id",
            "label",
            "split",
            "frame_folder"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing required columns.")

        for row in reader:

            split = row["split"].strip().lower()
            label_value = row["label"].strip().lower()

            if split in ("val", "valid"):
                split = "validation"

            if split not in groups:
                raise ValueError(f"Invalid split: {split}")

            if label_value in ("0", "real"):
                label = 0
            elif label_value in ("1", "fake"):
                label = 1
            else:
                raise ValueError(
                    f"Invalid label: {label_value}"
                )

            frame_folder = Path(row["frame_folder"])

            if not frame_folder.is_absolute():
                frame_folder = PROJECT_ROOT / frame_folder

            groups[split].append({
                "video": row["video_id"],
                "label": label,
                "frame_folder": frame_folder
            })

    return groups


# ==========================================
# IMAGE DATASET
# ==========================================

class TruthLensFrameDataset(Dataset):

    def __init__(self, video_groups):

        self.samples = []

        for group in video_groups:

            folder = group["frame_folder"]

            if not folder.exists():
                print(
                    f"[WARNING] Missing frame folder: {folder}"
                )
                continue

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

            for image_path in images:

                self.samples.append((
                    image_path,
                    group["label"]
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:

            image = image.convert("RGB")
            image = IMAGE_TRANSFORM(image)

        return image, torch.tensor(
            label,
            dtype=torch.long
        )


# ==========================================
# PREPARE DATA
# ==========================================

def prepare_data():

    print("\nLoading stratified video split...")

    groups = load_video_groups()

    for split in ("train", "validation", "test"):

        real_count = sum(
            item["label"] == 0
            for item in groups[split]
        )

        fake_count = sum(
            item["label"] == 1
            for item in groups[split]
        )

        print(
            f"{split.capitalize()}: "
            f"{len(groups[split])} videos "
            f"({real_count} real, {fake_count} fake)"
        )

    train_ids = {
        item["video"] for item in groups["train"]
    }

    val_ids = {
        item["video"] for item in groups["validation"]
    }

    test_ids = {
        item["video"] for item in groups["test"]
    }

    if (
        train_ids & val_ids
        or train_ids & test_ids
        or val_ids & test_ids
    ):
        raise RuntimeError("Video leakage detected!")

    train_dataset = TruthLensFrameDataset(groups["train"])
    val_dataset = TruthLensFrameDataset(groups["validation"])

    test_dataset = TruthLensFrameDataset(groups["test"])

    if len(train_dataset) == 0:
        raise RuntimeError("Training dataset is empty.")

    if len(val_dataset) == 0:
        raise RuntimeError("Validation dataset is empty.")

    if len(test_dataset) == 0:
        raise RuntimeError("Test dataset is empty.")

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nFrame counts:")
    print("Training frames:", len(train_dataset))
    print("Validation frames:", len(val_dataset))
    print("Test frames reserved:", len(test_dataset))

    print("Video leakage check: PASSED")

    return train_loader, val_loader


# ==========================================
# VALIDATION
# ==========================================

def validate_model(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            actual_labels.extend(
                labels.cpu().numpy().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().numpy().tolist()
            )

    if not actual_labels:
        raise RuntimeError("Validation dataset is empty.")

    return {
        "loss": total_loss / len(actual_labels),
        "accuracy": accuracy_score(
            actual_labels, predicted_labels
        ) * 100,
        "precision": precision_score(
            actual_labels, predicted_labels,
            zero_division=0
        ),
        "recall": recall_score(
            actual_labels, predicted_labels,
            zero_division=0
        ),
        "f1": f1_score(
            actual_labels, predicted_labels,
            zero_division=0
        )
    }


# ==========================================
# SAVE HISTORY
# ==========================================

def save_training_history(history):

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(history, file, indent=4)

    print("\n[INFO] V2 training history saved.")


# ==========================================
# TRAINING
# ==========================================

def train_model():

    print("=" * 60)
    print("TruthLens AI - Stratified Visual Model V2")
    print("=" * 60)

    print("Architecture: ResNet18")
    print("Weights: ImageNet pretrained")
    print("Device:", DEVICE)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Early stopping patience:", PATIENCE)

    set_random_seeds()

    train_loader, val_loader = prepare_data()

    model = TruthLensVisualClassifier().to(DEVICE)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Trainable parameters:", trainable_parameters)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": []
    }

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(MAX_EPOCHS):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        if total == 0:
            raise RuntimeError("Training dataset is empty.")

        train_loss = total_loss / total
        train_accuracy = 100 * correct / total

        val_results = validate_model(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(round(train_loss, 4))
        history["train_accuracy"].append(round(train_accuracy, 2))
        history["val_loss"].append(round(val_results["loss"], 4))
        history["val_accuracy"].append(round(val_results["accuracy"], 2))
        history["val_precision"].append(round(val_results["precision"], 4))
        history["val_recall"].append(round(val_results["recall"], 4))
        history["val_f1"].append(round(val_results["f1"], 4))

        print(f"\nEpoch {epoch + 1}/{MAX_EPOCHS}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_results['loss']:.4f}")
        print(f"Validation Accuracy: {val_results['accuracy']:.2f}%")
        print(f"Validation Precision: {val_results['precision']:.4f}")
        print(f"Validation Recall: {val_results['recall']:.4f}")
        print(f"Validation F1-score: {val_results['f1']:.4f}")

        # Save the checkpoint with the lowest validation loss.
        if val_results["loss"] < best_val_loss - MIN_DELTA:

            best_val_loss = val_results["loss"]
            best_epoch = epoch + 1

            epochs_without_improvement = 0

            save_model(model, MODEL_PATH)

            print("[INFO] Best V2 checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "No validation-loss improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        save_training_history(history)

        # Early stopping.
        if epochs_without_improvement >= PATIENCE:

            print("\n[INFO] Early stopping triggered.")
            break

    print("\n" + "=" * 60)
    print("V2 TRAINING COMPLETED")
    print("=" * 60)

    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Model saved at:", MODEL_PATH)
    print("History saved at:", HISTORY_PATH)


if __name__ == "__main__":
    train_model()
