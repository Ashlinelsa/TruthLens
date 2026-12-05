
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from visual_model.model_utils import load_model

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Select the validated checkpoint version here; keep the checkpoint files intact.
VISUAL_CHECKPOINT_VERSION = "v3_b"

MODEL_PATH = (
    PROJECT_DIR
    / "visual_model"
    / f"pretrained_visual_model_stratified_{VISUAL_CHECKPOINT_VERSION}.pth"
)

DEVICE = "cpu"

# Match the preprocessing used during visual model training.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

_model = None


def get_visual_model():
    global _model

    if _model is None:
        _model = load_model(MODEL_PATH, device=DEVICE)

    return _model


def get_visual_checkpoint_name():
    return MODEL_PATH.name


def predict_visual(frame_paths):

    if not frame_paths:
        raise ValueError("No video frames were provided.")

    model = get_visual_model()

    images = []

    for frame_path in frame_paths:
        frame_path = Path(frame_path)

        if not frame_path.exists():
            raise FileNotFoundError(
                f"Frame not found: {frame_path}"
            )

        with Image.open(frame_path) as image:
            image = image.convert("RGB")
            images.append(IMAGE_TRANSFORM(image))

    batch = torch.stack(images).to(DEVICE)

    model.eval()

    with torch.no_grad():
        logits = model(batch)
        probabilities = F.softmax(logits, dim=1)

        # Average predictions across all analyzed frames.
        average_probabilities = probabilities.mean(dim=0)
        frame_fake_probabilities = probabilities[:, 1].tolist()

    real_probability = float(average_probabilities[0])
    fake_probability = float(average_probabilities[1])

    prediction = int(torch.argmax(average_probabilities))

    return {
        "prediction": prediction,
        "label": "Fake" if prediction == 1 else "Real",
        "real_probability": real_probability,
        "fake_probability": fake_probability,
        "confidence": max(real_probability, fake_probability),
        "frames_analyzed": len(frame_paths),
        "frame_fake_probabilities": [
            float(probability)
            for probability in frame_fake_probabilities
        ],
        "checkpoint_name": get_visual_checkpoint_name(),
        "checkpoint_version": VISUAL_CHECKPOINT_VERSION
    }
