
import csv
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "reports" / "dataset_split.csv"

LANGUAGES = ["arabic", "english", "german", "hindi"]
SPLITS = ["train", "val", "test"]

counts = defaultdict(int)

with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        video_id = row["video_id"].strip().lower()
        label = row["label"].strip()
        split = row["split"].strip().lower()

        language = video_id.split("_")[0]

        if label == "0":
            category = "real"
        elif label == "1":
            category = "fake"
        else:
            print(f"Unknown label found: {label}")
            continue

        counts[(split, language, category)] += 1

print("=" * 75)
print("TruthLens AI - Dataset Language and Class Balance")
print("=" * 75)

for split in SPLITS:
    print(f"\n{split.upper()} SET")
    print("-" * 60)
    print(f"{'Language':<15}{'Real':<15}{'Fake':<15}{'Total':<15}")

    total_real = 0
    total_fake = 0

    for language in LANGUAGES:
        real = counts[(split, language, "real")]
        fake = counts[(split, language, "fake")]

        total_real += real
        total_fake += fake

        print(
            f"{language:<15}"
            f"{real:<15}"
            f"{fake:<15}"
            f"{real + fake:<15}"
        )

    print("-" * 60)
    print(
        f"{'TOTAL':<15}"
        f"{total_real:<15}"
        f"{total_fake:<15}"
        f"{total_real + total_fake:<15}"
    )

print("\nAnalysis completed.")
