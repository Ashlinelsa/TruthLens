
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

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

TEST_DIR = AUDIO_DIR / "test"

MODEL_PATH = (
    PROJECT_DIR
    / "audio_model"
    / "best_audio_model.pth"
)

BATCH_SIZE = 8
DEVICE = torch.device("cpu")


# --------------------------------------------------
# TEST DATASET
# --------------------------------------------------

class AudioEvaluationDataset(Dataset):

    def __init__(self):

        self.samples = []

        real_dir = TEST_DIR / "real"
        fake_dir = TEST_DIR / "fake"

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
        ).float()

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
# MODEL EVALUATION
# --------------------------------------------------

def evaluate():

    print("=" * 55)
    print("TRUTHLENS AI - AUDIO MODEL TEST EVALUATION")
    print("=" * 55)

    if not MODEL_PATH.exists():

        print("\n[ERROR] Trained audio model not found.")
        print("Train the model before evaluation.")
        return

    dataset = AudioEvaluationDataset()

    real_count = sum(
        label == 0 for _, label in dataset.samples
    )

    fake_count = sum(
        label == 1 for _, label in dataset.samples
    )

    print("\nTEST DATASET SUMMARY")
    print("-" * 35)

    print("Real videos:", real_count)
    print("Fake videos:", fake_count)
    print("Total videos:", len(dataset))

    if real_count != 15 or fake_count != 15:

        raise ValueError(
            "Expected 15 Real and 15 Fake test samples. "
            "Check the test audio folders."
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = TruthLensAudioClassifier().to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(DEVICE)

            outputs = model(features)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            actual_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())

    # Calculate evaluation metrics.
    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    precision = precision_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    f1 = f1_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    )

    # Display results.
    print("\nTEST RESULTS")
    print("-" * 35)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nCONFUSION MATRIX")
    print("Rows = Actual (Real, Fake)")
    print("Columns = Predicted (Real, Fake)")
    print(matrix)

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=[0, 1],
            target_names=["Real", "Fake"],
            zero_division=0
        )
    )

    # Check prediction distribution.
    real_predictions = sum(
        prediction == 0
        for prediction in predicted_labels
    )

    fake_predictions = sum(
        prediction == 1
        for prediction in predicted_labels
    )

    print("PREDICTION DISTRIBUTION")
    print("-" * 35)

    print("Predicted Real:", real_predictions)
    print("Predicted Fake:", fake_predictions)

    if real_predictions == 0 or fake_predictions == 0:

        print(
            "\n[WARNING] The model predicts only one class."
        )

    print("\nTest data was used only for final evaluation.")


if __name__ == "__main__":
    evaluate()
