
import csv
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from visual_model.model_utils import load_model


# ==========================================
# CONFIGURATION - STRATIFIED EXPERIMENT
# ==========================================

CSV_PATH = (
    PROJECT_ROOT / "reports" / "dataset_split_stratified.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "visual_model"
    / "pretrained_visual_model_stratified.pth"
)

REPORT_PATH = (
    PROJECT_ROOT / "reports"
    / "pretrained_visual_test_evaluation_stratified.txt"
)

BATCH_SIZE = 8
DEVICE = torch.device("cpu")

FRAME_PREFIX = "dataset_frame_"

# Must match pretrained ResNet18 training normalization.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# LOAD TEST VIDEOS
# ==========================================

def load_test_groups():

    test_groups = []

    with open(
        CSV_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "video_id",
            "label",
            "split",
            "frame_folder"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing required columns.")

        for row in reader:

            split = row["split"].strip().lower()

            if split != "test":
                continue

            label_name = row["label"].strip().lower()

            if label_name in ("0", "real"):
                label = 0
            elif label_name in ("1", "fake"):
                label = 1
            else:
                raise ValueError(f"Invalid label: {label_name}")

            folder = Path(row["frame_folder"])

            if not folder.is_absolute():
                folder = PROJECT_ROOT / folder

            test_groups.append({
                "video": row["video_id"],
                "label": label,
                "folder": folder
            })

    return test_groups


# ==========================================
# TEST DATASET
# ==========================================

class TruthLensTestDataset(Dataset):

    def __init__(self, test_groups):

        self.samples = []

        for group in test_groups:

            folder = group["folder"]

            if not folder.exists():
                print(f"[WARNING] Missing folder: {folder}")
                continue

            images = sorted([
                path for path in folder.iterdir()
                if (
                    path.is_file()
                    and path.name.startswith(FRAME_PREFIX)
                    and path.suffix.lower() in (
                        ".jpg", ".jpeg", ".png"
                    )
                )
            ])

            for image_path in images:

                self.samples.append((
                    image_path,
                    group["label"],
                    group["video"]
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label, video_id = self.samples[index]

        with Image.open(image_path) as image:

            image = image.convert("RGB")
            image = IMAGE_TRANSFORM(image)

        return (
            image,
            torch.tensor(label, dtype=torch.long),
            video_id
        )


# ==========================================
# METRICS DISPLAY
# ==========================================

def show_metrics(title, actual, predicted):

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

    print("\n" + title)
    print("-" * 45)

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nConfusion Matrix")
    print("Rows = Actual, Columns = Predicted")
    print("Labels: 0 = Real, 1 = Fake")
    print(matrix)

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0
    )

    print("\nClassification Report")
    print(report)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matrix": matrix,
        "report": report
    }


# ==========================================
# MAIN EVALUATION
# ==========================================

def evaluate_model():

    print("=" * 55)
    print("TruthLens AI - Stratified Visual Model Evaluation")
    print("=" * 55)

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Stratified split CSV not found: {CSV_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Stratified model not found: {MODEL_PATH}\n"
            "Train the stratified visual model first."
        )

    test_groups = load_test_groups()

    if not test_groups:
        raise RuntimeError("No reserved test videos found.")

    real_count = sum(
        group["label"] == 0 for group in test_groups
    )

    fake_count = sum(
        group["label"] == 1 for group in test_groups
    )

    print("\nReserved test videos:", len(test_groups))
    print("Real videos:", real_count)
    print("Fake videos:", fake_count)

    dataset = TruthLensTestDataset(test_groups)

    if len(dataset) == 0:
        raise RuntimeError("No dataset test frames found.")

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Test frames:", len(dataset))

    print("\nLoading stratified visual model...")

    model = load_model(MODEL_PATH, DEVICE)
    model.eval()

    frame_actual = []
    frame_predicted = []

    video_probabilities = defaultdict(list)
    video_actual = {}

    print("\nEvaluating reserved test frames...")

    with torch.no_grad():

        for images, labels, video_ids in dataloader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)

            fake_probabilities = probabilities[:, 1]

            predictions = outputs.argmax(dim=1)

            frame_actual.extend(
                labels.cpu().numpy().tolist()
            )

            frame_predicted.extend(
                predictions.cpu().numpy().tolist()
            )

            for index, video_id in enumerate(video_ids):

                fake_probability = (
                    fake_probabilities[index].item()
                )

                actual_label = int(labels[index].item())

                video_probabilities[video_id].append(
                    fake_probability
                )

                video_actual[video_id] = actual_label

    # ======================================
    # FRAME-LEVEL METRICS
    # ======================================

    frame_results = show_metrics(
        "FRAME-LEVEL TEST RESULTS",
        frame_actual,
        frame_predicted
    )

    # ======================================
    # VIDEO-LEVEL METRICS
    # ======================================

    video_actual_labels = []
    video_predicted_labels = []

    video_details = []

    for video_id, probabilities in video_probabilities.items():

        average_fake_probability = (
            sum(probabilities) / len(probabilities)
        )

        prediction = (
            1 if average_fake_probability >= 0.5 else 0
        )

        actual = video_actual[video_id]

        video_actual_labels.append(actual)
        video_predicted_labels.append(prediction)

        video_details.append({
            "video_id": video_id,
            "actual": actual,
            "fake_probability": average_fake_probability,
            "prediction": prediction,
            "frames": len(probabilities)
        })

    video_results = show_metrics(
        "VIDEO-LEVEL TEST RESULTS",
        video_actual_labels,
        video_predicted_labels
    )

    # ======================================
    # SAVE REPORT
    # ======================================

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "TRUTHLENS AI - STRATIFIED VISUAL MODEL EVALUATION\n"
        )
        file.write("=" * 58 + "\n")

        file.write(f"\nModel: {MODEL_PATH.name}\n")
        file.write(f"Dataset split: {CSV_PATH.name}\n")
        file.write(f"Reserved test videos: {len(test_groups)}\n")
        file.write(f"Real test videos: {real_count}\n")
        file.write(f"Fake test videos: {fake_count}\n")

        file.write("\nFRAME-LEVEL RESULTS\n")
        file.write("-" * 40 + "\n")
        file.write(f"Frames: {len(frame_actual)}\n")
        file.write(
            f"Accuracy: {frame_results['accuracy'] * 100:.2f}%\n"
        )
        file.write(
            f"Precision: {frame_results['precision']:.4f}\n"
        )
        file.write(
            f"Recall: {frame_results['recall']:.4f}\n"
        )
        file.write(
            f"F1-score: {frame_results['f1']:.4f}\n"
        )
        file.write(
            f"Confusion Matrix:\n{frame_results['matrix']}\n"
        )
        file.write(frame_results["report"])

        file.write("\n\nVIDEO-LEVEL RESULTS\n")
        file.write("-" * 40 + "\n")
        file.write(f"Videos: {len(video_actual_labels)}\n")
        file.write(
            f"Accuracy: {video_results['accuracy'] * 100:.2f}%\n"
        )
        file.write(
            f"Precision: {video_results['precision']:.4f}\n"
        )
        file.write(
            f"Recall: {video_results['recall']:.4f}\n"
        )
        file.write(
            f"F1-score: {video_results['f1']:.4f}\n"
        )
        file.write(
            f"Confusion Matrix:\n{video_results['matrix']}\n"
        )
        file.write(video_results["report"])

        file.write("\n\nINDIVIDUAL VIDEO PREDICTIONS\n")
        file.write("-" * 40 + "\n")

        for item in video_details:

            file.write(
                f"{item['video_id']}: "
                f"Actual={item['actual']}, "
                f"Predicted={item['prediction']}, "
                f"Fake probability={item['fake_probability']:.4f}, "
                f"Frames={item['frames']}\n"
            )

    print("\nEvaluation report saved:")
    print(REPORT_PATH)

    print("\nStratified visual model evaluation completed.")


if __name__ == "__main__":
    evaluate_model()
