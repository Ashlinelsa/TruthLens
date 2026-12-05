
from pathlib import Path
import json


def save_audio_features(features, file_path):
    """Save extracted audio features as JSON."""

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(features, file, indent=4)

    print(f"[INFO] Audio features saved: {file_path}")


def load_audio_features(file_path):
    """Load previously saved audio features."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Audio feature file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        features = json.load(file)

    return features


if __name__ == "__main__":
    print("=" * 50)
    print("TruthLens AI - Audio Model Utilities")
    print("=" * 50)

    sample_features = {
        "duration": 5.2,
        "sample_rate": 16000,
        "rms_energy": 0.035
    }

    test_path = Path("reports/audio_features_test.json")

    save_audio_features(sample_features, test_path)

    loaded_features = load_audio_features(test_path)

    print("Loaded features:", loaded_features)

    test_path.unlink()

    print("\nAudio utilities initialized successfully!")
