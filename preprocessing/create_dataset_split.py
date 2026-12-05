
from pathlib import Path
import csv
import random

PROJECT_DIR = Path(__file__).resolve().parent.parent
FRAME_DIR = PROJECT_DIR / "datasets" / "deepfake-video-9.6k" / "extracted_frames"
REPORT_DIR = PROJECT_DIR / "reports"

RANDOM_SEED = 42
SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15
}


def main():
    rng = random.Random(RANDOM_SEED)
    records = []

    print("=" * 50)
    print("TRUTHLENS AI - VIDEO-LEVEL DATASET SPLIT")
    print("=" * 50)

    for category in ["real", "fake"]:
        category_dir = FRAME_DIR / category

        if not category_dir.exists():
            raise FileNotFoundError(
                f"Missing dataset folder: {category_dir}"
            )

        videos = sorted(
            folder for folder in category_dir.iterdir()
            if folder.is_dir()
            and any(folder.rglob("*.jpg"))
        )

        rng.shuffle(videos)

        total = len(videos)
        train_count = int(total * SPLIT_RATIOS["train"])
        validation_count = int(total * SPLIT_RATIOS["validation"])

        train_videos = videos[:train_count]
        validation_videos = videos[
            train_count:train_count + validation_count
        ]
        test_videos = videos[train_count + validation_count:]

        for split_name, split_videos in [
            ("train", train_videos),
            ("validation", validation_videos),
            ("test", test_videos)
        ]:
            for video in split_videos:
                records.append({
                    "video_id": f"{category}/{video.name}",
                    "label": category,
                    "split": split_name,
                    "frame_folder": str(
                        video.relative_to(PROJECT_DIR)
                    )
                })

        print(f"\n{category.upper()} videos:")
        print("Training:", len(train_videos))
        print("Validation:", len(validation_videos))
        print("Testing:", len(test_videos))

    # Check that every video appears only once.
    video_ids = [record["video_id"] for record in records]

    if len(video_ids) != len(set(video_ids)):
        raise ValueError("Duplicate videos detected across splits!")

    # Save split manifest.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = REPORT_DIR / "dataset_split.csv"

    with output_file.open("w", newline="", encoding="utf-8") as file:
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
        writer.writerows(records)

    print("\n" + "=" * 50)
    print("SPLIT SUMMARY")
    print("=" * 50)
    print("Total videos:", len(records))
    print("Training:", sum(r["split"] == "train" for r in records))
    print("Validation:", sum(r["split"] == "validation" for r in records))
    print("Testing:", sum(r["split"] == "test" for r in records))
    print("\nVideo-level separation check: PASSED")
    print("Split manifest saved to:", output_file)


if __name__ == "__main__":
    main()
