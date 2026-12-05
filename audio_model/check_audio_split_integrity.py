
import csv
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent

MANIFEST = PROJECT_DIR / "reports" / "audio_dataset_manifest.csv"

records = []

with open(MANIFEST, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    records = list(reader)

print("=" * 55)
print("TRUTHLENS AI - AUDIO SPLIT INTEGRITY CHECK")
print("=" * 55)

split_ids = {}

for split in ["train", "val", "test"]:

    rows = [r for r in records if r["split"] == split]

    ids = {r["video_id"] for r in rows}
    split_ids[split] = ids

    print(f"\n{split.upper()}")
    print("Total videos:", len(rows))
    print("Unique video IDs:", len(ids))
    print("Labels:", dict(Counter(r["label"] for r in rows)))
    print("Statuses:", dict(Counter(r["status"] for r in rows)))

print("\nOVERLAP CHECK")
print("-" * 40)

overlap_found = False

splits = ["train", "val", "test"]

for i in range(len(splits)):
    for j in range(i + 1, len(splits)):

        first = splits[i]
        second = splits[j]

        overlap = split_ids[first] & split_ids[second]

        print(f"{first} vs {second}: {len(overlap)} overlapping IDs")

        if overlap:
            overlap_found = True
            print("Examples:", list(overlap)[:5])

print("\nFINAL RESULT")

if overlap_found:
    print("WARNING: Video IDs overlap between splits.")
else:
    print("PASS: No video ID overlap between splits.")

print("\nIntegrity check completed.")
