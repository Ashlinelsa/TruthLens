
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))

from visual_model.visual_classifier import TruthLensVisualClassifier


def save_model(model, file_path):

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "num_classes": 2,
        "architecture": "ResNet18",
        "class_names": ["Real", "Fake"]
    }

    torch.save(checkpoint, file_path)

    print(f"[INFO] Model saved successfully: {file_path}")


def load_model(file_path, device="cpu"):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {file_path}"
        )

    checkpoint = torch.load(
        file_path,
        map_location=device,
        weights_only=True
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Invalid model checkpoint format: {file_path}"
        )

    if checkpoint.get("architecture") != "ResNet18":
        raise ValueError(
            "Unsupported visual model architecture in checkpoint: "
            f"{checkpoint.get('architecture')!r}"
        )

    if checkpoint.get("num_classes") != 2:
        raise ValueError(
            "Visual model checkpoint must contain exactly two classes."
        )

    if checkpoint.get("class_names") != ["Real", "Fake"]:
        raise ValueError(
            "Visual model checkpoint class mapping must be "
            "['Real', 'Fake']."
        )

    if not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError(
            f"Checkpoint is missing model weights: {file_path}"
        )

    # Restore architecture without downloading ImageNet weights.
    model = TruthLensVisualClassifier(
        num_classes=checkpoint["num_classes"],
        pretrained=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    return model


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Model Utilities")
    print("=" * 50)

    # Create a temporary model for testing.
    model = TruthLensVisualClassifier(pretrained=False)

    test_path = Path("visual_model/test_checkpoint.pth")

    save_model(model, test_path)

    # Test checkpoint restoration.
    loaded_model = load_model(test_path)

    print("Architecture:", "ResNet18")
    print("Device:", "cpu")
    print("Checkpoint loading successful!")

    # Remove temporary test checkpoint.
    test_path.unlink()

    print("Temporary test checkpoint removed.")
