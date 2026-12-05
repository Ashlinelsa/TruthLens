
from pathlib import Path
import csv

from sklearn.model_selection import train_test_split


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR
    / "datasets"
    / "deepfake-video-9.6k"
    / "extracted_frames"
)

REPORT_DIR = PROJECT_DIR / "reports"
OUTPUT_CSV = REPORT_DIR / "dataset_split.csv"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_STATE = 42

FRAME_PREFIX = "dataset_frame_"
FRAME_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================
# COLLECT VIDEO GROUPS
# ==========================================

def get_video_groups():

    video_groups = []

    for label, category in enumerate(["real", "fake"]):

        category_dir = DATASET_DIR / category

        if not category_dir.exists():
            print(f"[WARNING] Folder not found: {category_dir}")
            continue

        for video_folder in sorted(category_dir.iterdir()):

            if not video_folder.is_dir():
                continue

            frames = sorted([
                frame
                for frame in video_folder.iterdir()
                if (
                    frame.is_file()
                    and frame.name.startswith(FRAME_PREFIX)
                    and frame.suffix.lower() in FRAME_EXTENSIONS
                )
            ])

            if frames:

                video_groups.append({
                    "video_id": video_folder.name,
                    "label": label,
                    "split": None,
                    "frame_folder": str(video_folder.resolve()),
                    "frames": frames
                })

    return video_groups


# ==========================================
# SAVE SPLIT CSV
# ==========================================

def save_split_csv(train_groups, val_groups, test_groups):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for split_name, groups in [
        ("train", train_groups),
        ("val", val_groups),
        ("test", test_groups)
    ]:

        for group in groups:

            rows.append({
                "video_id": group["video_id"],
                "label": group["label"],
                "split": split_name,
                "frame_folder": group["frame_folder"]
            })

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video_id",
                "label",
                "split",
                "frame_folder"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSplit CSV saved: {OUTPUT_CSV}")


# ==========================================
# DATASET SPLITTING
# ==========================================

def split_dataset():

    print("=" * 50)
    print("TruthLens AI - Video-Level Dataset Splitting")
    print("=" * 50)

    groups = get_video_groups()

    real_groups = [
        group for group in groups
        if group["label"] == 0
    ]

    fake_groups = [
        group for group in groups
        if group["label"] == 1
    ]

    print("\nCollected Dataset")
    print("-" * 40)
    print(f"Real videos: {len(real_groups)}")
    print(f"Fake videos: {len(fake_groups)}")
    print(f"Total videos: {len(groups)}")

    if len(real_groups) < 3 or len(fake_groups) < 3:
        print("\n[ERROR] Need at least 3 videos per class.")
        return None

    # First split: training and temporary data.
    train_groups, temp_groups = train_test_split(
        groups,
        test_size=(1 - TRAIN_RATIO),
        random_state=RANDOM_STATE,
        stratify=[group["label"] for group in groups]
    )

    # Second split: validation and testing.
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=[group["label"] for group in temp_groups]
    )

    # ======================================
    # SUMMARY
    # ======================================

    print("\nDataset Split Summary")
    print("-" * 40)

    print(f"Training videos: {len(train_groups)}")
    print(f"Validation videos: {len(val_groups)}")
    print(f"Testing videos: {len(test_groups)}")

    for name, subset in [
        ("Training", train_groups),
        ("Validation", val_groups),
        ("Testing", test_groups)
    ]:

        real_count = sum(
            group["label"] == 0 for group in subset
        )

        fake_count = sum(
            group["label"] == 1 for group in subset
        )

        print(
            f"{name}: Real={real_count}, Fake={fake_count}"
        )

    # ======================================
    # CHECK VIDEO LEAKAGE
    # ======================================

    train_ids = {group["video_id"] for group in train_groups}
    val_ids = {group["video_id"] for group in val_groups}
    test_ids = {group["video_id"] for group in test_groups}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("\nVideo leakage check: PASSED")

    # Save CSV for the training module.
    save_split_csv(
        train_groups,
        val_groups,
        test_groups
    )

    return train_groups, val_groups, test_groups


if __name__ == "__main__":
    split_dataset()
