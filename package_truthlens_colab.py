
from pathlib import Path
import shutil
import zipfile
import csv
import tempfile

ROOT = Path(r"C:\TruthLens_AI")
OUTPUT = ROOT / "TruthLens_AI_Colab.zip"

print("Preparing TruthLens AI for Google Colab...")

with tempfile.TemporaryDirectory() as temp:
    staging = Path(temp) / "TruthLens_AI"

    # Copy project source-code folders
    source_folders = [
        "application",
        "audio_model",
        "explainable_ai",
        "multimodal_fusion",
        "preprocessing",
        "text_model",
        "visual_model",
        "experiments",
    ]

    for folder in source_folders:
        source = ROOT / folder
        if source.exists():
            shutil.copytree(
                source,
                staging / folder,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", ".DS_Store"
                ),
                dirs_exist_ok=True
            )
            print("Included source:", folder)

    # Copy extracted video frames
    frame_source = (
        ROOT / "datasets" / "deepfake-video-9.6k"
        / "extracted_frames"
    )

    if frame_source.exists():
        shutil.copytree(
            frame_source,
            staging / "datasets" / "deepfake-video-9.6k"
            / "extracted_frames",
            dirs_exist_ok=True
        )
        print("Included extracted frames")

    # Copy processed audio features
    audio_source = (
        ROOT / "datasets" / "deepfake-video-9.6k"
        / "processed" / "audio"
    )

    if audio_source.exists():
        shutil.copytree(
            audio_source,
            staging / "datasets" / "deepfake-video-9.6k"
            / "processed" / "audio",
            dirs_exist_ok=True
        )
        print("Included processed audio features")

    # Copy reports and dataset split
    reports_source = ROOT / "reports"

    if reports_source.exists():
        shutil.copytree(
            reports_source,
            staging / "reports",
            ignore=shutil.ignore_patterns(
                "*original*", "*backup*", "*.bak"
            ),
            dirs_exist_ok=True
        )

    # Make a portable copy of the stratified split CSV
    split_file = reports_source / "dataset_split_stratified.csv"

    if split_file.exists():
        portable_file = (
            staging / "reports" / "dataset_split_stratified.csv"
        )

        with open(split_file, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fields = reader.fieldnames

        for row in rows:
            path = row.get("frame_folder", "")
            marker = "extracted_frames\\"
            marker2 = "extracted_frames/"

            if marker in path:
                path = path.split(marker, 1)[1]
            elif marker2 in path:
                path = path.split(marker2, 1)[1]

            if path:
                row["frame_folder"] = (
                    "datasets/deepfake-video-9.6k/"
                    "extracted_frames/" + path.replace("\\", "/")
                )

        with open(portable_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        print("Created portable stratified dataset split")

    # Add dependency instructions
    requirements = """
numpy
pandas
pillow
opencv-python-headless
librosa
soundfile
imageio-ffmpeg
joblib
scikit-learn==1.6.1
faster-whisper
streamlit
"""

    (staging / "requirements_colab.txt").write_text(
        requirements.strip() + "\n",
        encoding="utf-8"
    )

    # Create project ZIP
    if OUTPUT.exists():
        OUTPUT.unlink()

    with zipfile.ZipFile(
        OUTPUT, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for file in staging.rglob("*"):
            if file.is_file():
                archive.write(
                    file,
                    file.relative_to(staging.parent)
                )

print("\nPACKAGE CREATED SUCCESSFULLY")
print("Location:", OUTPUT)
print("Size (MB):", round(OUTPUT.stat().st_size / (1024 * 1024), 2))
