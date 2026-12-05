
import csv
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "deepfake-video-9.6k"
CSV_FILE = ROOT / "reports" / "dataset_split_stratified.csv"
OUTPUT = ROOT / "text_upload"
ZIP_FILE = ROOT / "text_upload.zip"

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

OUTPUT.mkdir(parents=True)

copied = 0
missing = []

with CSV_FILE.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        video_id = row["video_id"]
        label = int(row["label"])

        source_folder = "Real" if label == 0 else "Fake"
        source = DATASET / source_folder / f"{video_id}.mp4"

        if not source.exists():
            missing.append(str(source))
            continue

        destination_folder = OUTPUT / source_folder
        destination_folder.mkdir(exist_ok=True)
        shutil.copy2(source, destination_folder / source.name)
        copied += 1

shutil.copy2(CSV_FILE, OUTPUT / "dataset_split_stratified.csv")

if missing:
    print("ERROR: Some videos were not found:")
    for path in missing:
        print(path)
    print(f"Copied {copied} videos. ZIP was not created.")
else:
    with zipfile.ZipFile(ZIP_FILE, "w", zipfile.ZIP_STORED) as archive:
        for file in OUTPUT.rglob("*"):
            if file.is_file():
                archive.write(file, file.relative_to(OUTPUT))

    print("UPLOAD PACKAGE CREATED")
    print(f"Videos copied: {copied}")
    print(f"ZIP location: {ZIP_FILE}")
    print(f"ZIP size: {ZIP_FILE.stat().st_size / (1024**3):.2f} GB")
