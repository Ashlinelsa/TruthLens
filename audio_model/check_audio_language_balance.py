
import csv
from pathlib import Path
from collections import defaultdict, Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT_DIR / "reports" / "audio_dataset_manifest.csv"

counts = defaultdict(Counter)

with open(MANIFEST, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        video_id = row["video_id"]
        language = video_id.split("_")[0].lower()
        split = row["split"].lower()
        label = row["label"].lower()

        counts[(split, language)][label] += 1

print("=" * 65)
print("TRUTHLENS AI - AUDIO LANGUAGE DISTRIBUTION")
print("=" * 65)

for split in ["train", "val", "test"]:

    print(f"\n{split.upper()}")
    print("-" * 50)
    print(f"{'Language':<15}{'Real':<12}{'Fake':<12}{'Total':<10}")

    for language in ["arabic", "english", "german", "hindi"]:

        real = counts[(split, language)]["real"]
        fake = counts[(split, language)]["fake"]

        print(
            f"{language:<15}{real:<12}{fake:<12}{real + fake:<10}"
        )

print("\nLanguage distribution check completed.")
