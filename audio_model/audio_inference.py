
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import librosa
import numpy as np
import torch
import torch.nn.functional as F

from audio_model.audio_classifier import TruthLensAudioClassifier


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "audio_model" / "best_audio_model.pth"

SAMPLE_RATE = 16000
MAX_DURATION = 5
N_MELS = 128


def create_audio_features(video_path):
    """Extract audio and reproduce the training Mel-spectrogram pipeline."""

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = Path(temp_dir) / "uploaded_audio.wav"

        command = [
            ffmpeg_path,
            "-y",
            "-i", str(video_path),
            "-vn",
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-t", str(MAX_DURATION),
            "-acodec", "pcm_s16le",
            str(audio_path)
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=60
        )

        if result.returncode != 0 or not audio_path.exists():
            raise RuntimeError(
                "Could not extract audio. "
                "The video may not contain an audio stream."
            )

        audio, sr = librosa.load(
            str(audio_path),
            sr=SAMPLE_RATE,
            mono=True,
            duration=MAX_DURATION
        )

        if len(audio) == 0:
            raise ValueError("The extracted audio is empty.")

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

        mel_tensor = torch.tensor(
            mel_db,
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)

        mel_tensor = F.interpolate(
            mel_tensor,
            size=(128, 128),
            mode="bilinear",
            align_corners=False
        )

        return mel_tensor


def predict_audio(video_path):
    """Predict Real/Fake audio class for an uploaded video."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Audio model not found: {MODEL_PATH}"
        )

    features = create_audio_features(video_path)

    model = TruthLensAudioClassifier(num_classes=2)

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        logits = model(features)
        probabilities = torch.softmax(logits, dim=1)[0]

    real_probability = float(probabilities[0])
    fake_probability = float(probabilities[1])

    prediction = int(torch.argmax(probabilities))

    return {
        "prediction": prediction,
        "label": "Fake" if prediction == 1 else "Real",
        "real_probability": real_probability,
        "fake_probability": fake_probability,
        "confidence": float(probabilities[prediction]),
    }
