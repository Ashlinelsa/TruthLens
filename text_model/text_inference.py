
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import joblib
import librosa
import numpy as np
from faster_whisper import WhisperModel

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR
    / "text_model"
    / "truthlens_text_combined_model.joblib"
)

SAMPLE_RATE = 16000
MAX_DURATION = 30

_whisper_model = None
_text_model = None


def get_whisper_model():
    global _whisper_model

    if _whisper_model is None:
        _whisper_model = WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8"
        )

    return _whisper_model


def get_text_model():
    global _text_model

    if _text_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Text model not found: {MODEL_PATH}"
            )

        _text_model = joblib.load(MODEL_PATH)

    return _text_model


def extract_transcript(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory() as temp_dir:

        audio_path = Path(temp_dir) / "transcription_audio.wav"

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
            timeout=90
        )

        if result.returncode != 0 or not audio_path.exists():
            raise RuntimeError(
                "Could not extract audio. "
                "The video may not contain an audio stream."
            )

        # Load WAV audio with librosa to bypass PyAV decoding.
        audio, _ = librosa.load(
            str(audio_path),
            sr=SAMPLE_RATE,
            mono=True
        )

        if len(audio) == 0:
            raise RuntimeError(
                "The extracted audio is empty."
            )

        whisper = get_whisper_model()

        segments, info = whisper.transcribe(
            audio,
            beam_size=1,
            vad_filter=True
        )

        transcript = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        return {
            "transcript": transcript,
            "language": info.language,
            "language_probability": float(
                info.language_probability
            )
        }


def predict_text(video_path):

    transcription = extract_transcript(video_path)
    transcript = transcription["transcript"]

    if not transcript:
        return {
            "prediction": 0,
            "label": "Insufficient Speech",
            "real_probability": None,
            "fake_probability": None,
            "confidence": None,
            "transcript": "",
            "language": transcription["language"]
        }

    model = get_text_model()

    probabilities = model.predict_proba([transcript])[0]
    classes = list(model.classes_)

    fake_index = classes.index(1)
    real_index = classes.index(0)

    fake_probability = float(probabilities[fake_index])
    real_probability = float(probabilities[real_index])

    prediction = int(fake_probability >= 0.5)

    return {
        "prediction": prediction,
        "label": (
            "Potentially Misleading"
            if prediction == 1
            else "No Misleading Pattern Detected"
        ),
        "real_probability": real_probability,
        "fake_probability": fake_probability,
        "confidence": max(
            real_probability,
            fake_probability
        ),
        "transcript": transcript,
        "language": transcription["language"]
    }
