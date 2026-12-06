from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms

from visual_model.model_utils import load_model
from audio_model.audio_feature_extractor import extract_audio_features


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_DIR / "random_forest_implementation" / "models"

VISUAL_MODEL_PATH = MODEL_DIR / "visual_random_forest.joblib"
AUDIO_MODEL_PATH = MODEL_DIR / "audio_random_forest.joblib"

VISUAL_CHECKPOINT = (
    PROJECT_DIR
    / "visual_model"
    / "pretrained_visual_model_stratified_v3_b.pth"
)

DEVICE = "cpu"
FRAMES_PER_VIDEO = 10

CLASS_NAMES = ["Real", "Fake"]


# --------------------------------------------------
# IMAGE TRANSFORMATION
# Must match training preprocessing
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
# LOAD RANDOM FOREST MODELS
# --------------------------------------------------

def load_random_forest_models():

    if not VISUAL_MODEL_PATH.exists():
        raise FileNotFoundError(VISUAL_MODEL_PATH)

    if not AUDIO_MODEL_PATH.exists():
        raise FileNotFoundError(AUDIO_MODEL_PATH)

    visual_model = joblib.load(VISUAL_MODEL_PATH)
    audio_model = joblib.load(AUDIO_MODEL_PATH)

    return visual_model, audio_model


# --------------------------------------------------
# LOAD VISUAL FEATURE EXTRACTOR
# --------------------------------------------------

def load_visual_extractor():

    model = load_model(
        VISUAL_CHECKPOINT,
        device=DEVICE
    )

    extractor = nn.Sequential(
        *list(model.model.children())[:-1]
    )

    extractor.eval()

    return extractor


# --------------------------------------------------
# EXTRACT VIDEO FRAMES
# --------------------------------------------------

def extract_video_frames(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open uploaded video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("Video contains no readable frames.")

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        min(FRAMES_PER_VIDEO, total_frames),
        dtype=int
    )

    frames = []

    for index in frame_indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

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

    if not frames:
        raise ValueError("Could not extract video frames.")

    return frames


# --------------------------------------------------
# EXTRACT VISUAL FEATURES
# --------------------------------------------------

def extract_visual_features(video_path, extractor):

    frames = extract_video_frames(video_path)

    tensors = torch.stack([
        IMAGE_TRANSFORM(frame)
        for frame in frames
    ]).to(DEVICE)

    with torch.no_grad():

        features = extractor(tensors)

        features = features.flatten(start_dim=1)

        video_features = features.mean(dim=0)

    feature_values = video_features.cpu().numpy().reshape(1, -1)

    columns = [
        f"feature_{i}"
        for i in range(feature_values.shape[1])
    ]

   
    return pd.DataFrame(feature_values, columns=columns)


# --------------------------------------------------
# PREDICTION RESULT FORMAT
# --------------------------------------------------

def format_prediction(model, features):

    prediction = int(model.predict(features)[0])

    probabilities = model.predict_proba(features)[0]

    fake_probability = float(probabilities[1])

    confidence = float(probabilities[prediction])

    return {
        "prediction": prediction,
        "label": CLASS_NAMES[prediction],
        "confidence": confidence,
        "fake_probability": fake_probability,
        "real_probability": float(probabilities[0]),
        "fake_probability_percent": round(
            fake_probability * 100, 2
        )
    }


# --------------------------------------------------
# VISUAL RANDOM FOREST PREDICTION
# --------------------------------------------------

def predict_visual_rf(video_path):

    visual_model, _ = load_random_forest_models()

    extractor = load_visual_extractor()

    features = extract_visual_features(
        video_path,
        extractor
    )

    result = format_prediction(
        visual_model,
        features
    )

    result["model"] = "Visual Random Forest"

    return result


# --------------------------------------------------
# AUDIO RANDOM FOREST PREDICTION
# --------------------------------------------------

def predict_audio_rf(video_path):

    import imageio_ffmpeg
    import subprocess

    temp_audio = (
        PROJECT_DIR
        / "random_forest_implementation"
        / "features"
        / "_rf_temporary_audio.wav"
    )

    try:

        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            str(temp_audio)
        ]

        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True
        )

        audio_features = extract_audio_features(temp_audio)

        if audio_features is None:
            raise ValueError("Audio feature extraction failed.")

        feature_values = {
            "duration": audio_features["duration"],
            "sample_rate": audio_features["sample_rate"],
            "rms_energy": audio_features["rms_energy"],
            "zero_crossing_rate": audio_features["zero_crossing_rate"],
            "spectral_centroid": audio_features["spectral_centroid"]
        }

        for index, value in enumerate(audio_features["mfcc"], start=1):
            feature_values[f"mfcc_{index}"] = value

        features = pd.DataFrame([feature_values])

        _, audio_model = load_random_forest_models()

        result = format_prediction(
            audio_model,
            features
        )

        result["model"] = "Audio Random Forest"

        return result

    finally:

        if temp_audio.exists():
            temp_audio.unlink()