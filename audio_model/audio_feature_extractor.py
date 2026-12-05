
from pathlib import Path

import librosa
import numpy as np


def extract_audio_features(audio_path):
    """Extract basic numerical audio features."""

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    try:
        waveform, sample_rate = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )

        if len(waveform) == 0:
            raise ValueError("Audio file contains no audio samples.")

        duration = librosa.get_duration(
            y=waveform,
            sr=sample_rate
        )

        rms = librosa.feature.rms(y=waveform)

        zero_crossing = librosa.feature.zero_crossing_rate(
            waveform
        )

        spectral_centroid = librosa.feature.spectral_centroid(
            y=waveform,
            sr=sample_rate
        )

        mfcc = librosa.feature.mfcc(
            y=waveform,
            sr=sample_rate,
            n_mfcc=13
        )

        features = {
            "duration": float(duration),
            "sample_rate": int(sample_rate),
            "rms_energy": float(np.mean(rms)),
            "zero_crossing_rate": float(np.mean(zero_crossing)),
            "spectral_centroid": float(np.mean(spectral_centroid)),
            "mfcc": np.mean(mfcc, axis=1).tolist()
        }

        return features

    except Exception as error:
        print(
            f"[ERROR] Could not process {audio_path.name}: {error}"
        )
        return None


def extract_mel_spectrogram(audio_path):
    """Extract a normalized 128 x 128 Mel spectrogram."""

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    try:
        waveform, sample_rate = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )

        if len(waveform) == 0:
            raise ValueError("Audio file contains no audio samples.")

        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=sample_rate,
            n_mels=128,
            n_fft=1024,
            hop_length=256
        )

        mel_db = librosa.power_to_db(
            mel,
            ref=np.max
        )

        # Make every spectrogram exactly 128 frames wide.
        mel_db = librosa.util.fix_length(
            mel_db,
            size=128,
            axis=1
        )

        # Normalize the spectrogram.
        mel_db = (
            mel_db - mel_db.mean()
        ) / (
            mel_db.std() + 1e-8
        )

        return mel_db.astype(np.float32)

    except Exception as error:
        print(
            f"[ERROR] Mel spectrogram extraction failed: {error}"
        )
        return None


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Audio Feature Extraction")
    print("=" * 50)

    print("\nLibrosa version:", librosa.__version__)

    print("\nAudio feature extraction:")
    print("- Duration")
    print("- RMS energy")
    print("- Zero-crossing rate")
    print("- Spectral centroid")
    print("- 13 MFCC features")

    print("\nMel spectrogram configuration:")
    print("- Mel bands: 128")
    print("- Target frames: 128")
    print("- Expected shape: (128, 128)")

    print("\nAudio feature extractor initialized successfully!")
