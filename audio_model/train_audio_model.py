
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from audio_model.audio_classifier import TruthLensAudioClassifier


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

AUDIO_DIR = (
    PROJECT_DIR
    / "datasets"
    / "deepfake-video-9.6k"
    / "processed"
    / "audio"
)

TRAIN_DIR = AUDIO_DIR / "train"
VAL_DIR = AUDIO_DIR / "val"

MODEL_PATH = (
    PROJECT_DIR
    / "audio_model"
    / "best_audio_model.pth"
)

BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.0001

DEVICE = torch.device("cpu")

CLASS_NAMES = ["Real", "Fake"]

torch.manual_seed(42)


# --------------------------------------------------
# AUDIO DATASET
# --------------------------------------------------

class AudioDataset(Dataset):

    def __init__(self, split_dir):

        self.samples = []

        real_dir = split_dir / "real"
        fake_dir = split_dir / "fake"

        for file in sorted(real_dir.glob("*.pt")):
            self.samples.append((file, 0))

        for file in sorted(fake_dir.glob("*.pt")):
            self.samples.append((file, 1))

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        file_path, label = self.samples[index]

        features = torch.load(
            file_path,
            map_location="cpu",
            weights_only=True
        )

        features = features.float()

        if tuple(features.shape) != (1, 128, 128):

            raise ValueError(
                f"Invalid audio feature shape in {file_path}: "
                f"{tuple(features.shape)}"
            )

        return (
            features,
            torch.tensor(label, dtype=torch.long)
        )


# --------------------------------------------------
# VALIDATION FUNCTION
# --------------------------------------------------

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(features)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    average_loss = total_loss / max(1, len(loader))

    accuracy = correct / total if total > 0 else 0.0

    return average_loss, accuracy


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def train():

    print("=" * 60)
    print("TRUTHLENS AI - AUDIO MODEL TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)

    # Load the predefined training and validation datasets.
    train_dataset = AudioDataset(TRAIN_DIR)
    val_dataset = AudioDataset(VAL_DIR)

    train_real = sum(
        label == 0 for _, label in train_dataset.samples
    )

    train_fake = sum(
        label == 1 for _, label in train_dataset.samples
    )

    val_real = sum(
        label == 0 for _, label in val_dataset.samples
    )

    val_fake = sum(
        label == 1 for _, label in val_dataset.samples
    )

    print("\nDATASET SUMMARY")
    print("-" * 40)

    print("Training Real:", train_real)
    print("Training Fake:", train_fake)
    print("Training Total:", len(train_dataset))

    print("\nValidation Real:", val_real)
    print("Validation Fake:", val_fake)
    print("Validation Total:", len(val_dataset))

    # Verify expected dataset sizes.
    if (
        len(train_dataset) != 140
        or train_real != 70
        or train_fake != 70
    ):

        raise ValueError(
            "Training dataset does not match expected "
            "140 videos with 70 Real and 70 Fake."
        )

    if (
        len(val_dataset) != 30
        or val_real != 15
        or val_fake != 15
    ):

        raise ValueError(
            "Validation dataset does not match expected "
            "30 videos with 15 Real and 15 Fake."
        )

    # Data loaders.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Initialize model.
    model = TruthLensAudioClassifier().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = -1.0
    best_val_loss = float("inf")

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nSTARTING TRAINING")
    print("-" * 40)

    for epoch in range(EPOCHS):

        model.train()

        total_train_loss = 0.0
        correct = 0
        total = 0

        for features, labels in train_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(features)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

        train_loss = (
            total_train_loss / max(1, len(train_loader))
        )

        train_accuracy = (
            correct / total if total > 0 else 0.0
        )

        # Validation uses only the predefined validation set.
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"\nEpoch [{epoch + 1}/{EPOCHS}]"
        )

        print(f"Training Loss      : {train_loss:.4f}")
        print(f"Training Accuracy  : {train_accuracy:.4f}")
        print(f"Validation Loss    : {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")

        # Save the best model using validation performance.
        if (
            val_accuracy > best_accuracy
            or (
                val_accuracy == best_accuracy
                and val_loss < best_val_loss
            )
        ):

            best_accuracy = val_accuracy
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("[OK] Best audio model saved.")

    print("\n" + "=" * 60)
    print("AUDIO MODEL TRAINING COMPLETED")
    print("=" * 60)

    print("Best Validation Accuracy:", best_accuracy)
    print("Best Validation Loss:", best_val_loss)
    print("Model saved at:", MODEL_PATH)

    print("\nNote: Test data was not used during training.")


if __name__ == "__main__":
    train()
