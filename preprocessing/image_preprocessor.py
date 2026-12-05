
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset, DataLoader


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path("datasets/deepfake-video-9.6k")

REAL_DIR = DATASET_DIR / "extracted_frames" / "real"
FAKE_DIR = DATASET_DIR / "extracted_frames" / "fake"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

DEVICE = torch.device("cpu")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Only use frames extracted for dataset training.
DATASET_FRAME_PREFIX = "dataset_frame_"


# ==========================================
# IMAGE DATASET
# ==========================================

class TruthLensImageDataset(Dataset):

    def __init__(self, real_dir, fake_dir):

        self.image_paths = []

        # Label 0 = Real
        if real_dir.exists():

            for image in real_dir.rglob("*"):

                if (
                    image.is_file()
                    and image.name.startswith(DATASET_FRAME_PREFIX)
                    and image.suffix.lower() in IMAGE_EXTENSIONS
                ):
                    self.image_paths.append((image, 0))

        # Label 1 = Fake
        if fake_dir.exists():

            for image in fake_dir.rglob("*"):

                if (
                    image.is_file()
                    and image.name.startswith(DATASET_FRAME_PREFIX)
                    and image.suffix.lower() in IMAGE_EXTENSIONS
                ):
                    self.image_paths.append((image, 1))

        self.image_paths.sort(key=lambda item: str(item[0]))

        real_count = sum(
            1 for _, label in self.image_paths if label == 0
        )

        fake_count = sum(
            1 for _, label in self.image_paths if label == 1
        )

        print(f"Real images: {real_count}")
        print(f"Fake images: {fake_count}")
        print(f"Total images: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path, label = self.image_paths[index]

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        # OpenCV BGR to RGB.
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            IMAGE_SIZE
        )

        # Normalize pixels from 0-255 to 0-1.
        image = image.astype("float32") / 255.0

        # Convert HWC to CHW.
        image = torch.from_numpy(image).permute(2, 0, 1)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label


# ==========================================
# DATALOADER
# ==========================================

def create_dataloader():

    dataset = TruthLensImageDataset(
        REAL_DIR,
        FAKE_DIR
    )

    if len(dataset) == 0:

        print("\n[INFO] No dataset frames found.")
        print("Run the controlled frame extraction first.")

        return None

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    return dataloader


# ==========================================
# TEST IMAGE PREPROCESSING
# ==========================================

def main():

    print("=" * 50)
    print(" TruthLens AI - Image Preprocessing")
    print("=" * 50)

    print(f"\nDevice: {DEVICE}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")

    dataloader = create_dataloader()

    if dataloader is None:
        return

    images, labels = next(iter(dataloader))

    print("\nPreprocessing successful!")

    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")

    print(
        f"Pixel value range: "
        f"{images.min():.2f} to {images.max():.2f}"
    )

    print("\nClass labels:")
    print("Real = 0")
    print("Fake = 1")


if __name__ == "__main__":
    main()
