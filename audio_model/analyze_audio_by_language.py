
import sys
from pathlib import Path
from collections import defaultdict

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from audio_model.audio_classifier import TruthLensAudioClassifier


MANIFEST_PATH = PROJECT_ROOT / "reports" / "audio_dataset_manifest.csv"
MODEL_PATH = PROJECT_ROOT / "audio_model" / "best_audio_model.pth"

DEVICE = torch.device("cpu")


def resolve_feature_path(value):
    path = Path(str(value))

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path


def main():

    print("=" * 60)
    print("TruthLens AI - Audio Performance by Language")
    print("=" * 60)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    df = pd.read_csv(MANIFEST_PATH)

    required_columns = {"video_id", "label", "split", "feature_path"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing manifest columns: {missing}")

    # Use validation data only. Do not load the test split.
    val_df = df[
        df["split"].astype(str).str.lower() == "val"
    ].copy()

    if val_df.empty:
        raise ValueError("No validation records found in the manifest.")

    print(f"\nValidation videos found: {len(val_df)}")

    # Load the saved CNN.
    model = TruthLensAudioClassifier(num_classes=2)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    results = defaultdict(lambda: {"actual": [], "predicted": []})

    print("\nEvaluating validation samples...\n")

    for _, row in val_df.iterrows():

        video_id = str(row["video_id"])
        language = video_id.split("_")[0].lower()

        label_text = str(row["label"]).strip().lower()

        if label_text in ("real", "0"):
            actual_label = 0
        elif label_text in ("fake", "1"):
            actual_label = 1
        else:
            raise ValueError(
                f"Unknown label '{row['label']}' for {video_id}"
            )

        feature_path = resolve_feature_path(row["feature_path"])

        if not feature_path.exists():
            raise FileNotFoundError(
                f"Feature file not found: {feature_path}"
            )

        features = torch.load(
            feature_path,
            map_location=DEVICE,
            weights_only=True
        )

        if not isinstance(features, torch.Tensor):
            raise TypeError(f"Invalid feature tensor: {feature_path}")

        if features.ndim == 3:
            features = features.unsqueeze(0)

        with torch.no_grad():
            output = model(features.to(DEVICE))
            predicted_label = int(torch.argmax(output, dim=1).item())

        results[language]["actual"].append(actual_label)
        results[language]["predicted"].append(predicted_label)

    print("=" * 60)
    print("LANGUAGE-WISE VALIDATION RESULTS")
    print("=" * 60)

    for language in sorted(results):

        actual = results[language]["actual"]
        predicted = results[language]["predicted"]

        accuracy = accuracy_score(actual, predicted)
        precision = precision_score(
            actual, predicted, zero_division=0
        )
        recall = recall_score(
            actual, predicted, zero_division=0
        )
        f1 = f1_score(
            actual, predicted, zero_division=0
        )

        matrix = confusion_matrix(
            actual, predicted, labels=[0, 1]
        )

        print(f"\nLanguage: {language.upper()}")
        print(f"Samples: {len(actual)}")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")
        print("Confusion Matrix:")
        print(matrix)

    print("\n" + "=" * 60)
    print("Language-wise validation analysis completed.")
    print("Only validation data was evaluated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
