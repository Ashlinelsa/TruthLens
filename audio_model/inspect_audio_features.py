
from pathlib import Path
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent

AUDIO_DIR = (
    PROJECT_DIR
    / "datasets"
    / "deepfake-video-9.6k"
    / "processed"
    / "audio"
)

SPLITS = ["train", "val"]


def inspect_folder(folder):

    files = sorted(folder.glob("*.pt"))

    if not files:
        print("No files found:", folder)
        return

    print(f"\nFolder: {folder}")
    print("Total samples:", len(files))

    means = []
    stds = []

    for file in files:

        tensor = torch.load(
            file,
            map_location="cpu",
            weights_only=True
        ).float()

        if tuple(tensor.shape) != (1, 128, 128):
            print("INVALID SHAPE:", file.name, tensor.shape)
            continue

        means.append(tensor.mean().item())
        stds.append(tensor.std().item())

    print("Average tensor mean:", sum(means) / len(means))
    print("Average tensor std :", sum(stds) / len(stds))

    print("\nFirst 5 samples:")

    for file in files[:5]:

        tensor = torch.load(
            file,
            map_location="cpu",
            weights_only=True
        ).float()

        print(
            file.name,
            "| min:", round(tensor.min().item(), 4),
            "| max:", round(tensor.max().item(), 4),
            "| mean:", round(tensor.mean().item(), 4),
            "| std:", round(tensor.std().item(), 4)
        )


print("=" * 55)
print("TRUTHLENS AI - AUDIO FEATURE DIAGNOSTICS")
print("=" * 55)

for split in SPLITS:

    print(f"\n{'=' * 20} {split.upper()} {'=' * 20}")

    inspect_folder(AUDIO_DIR / split / "real")
    inspect_folder(AUDIO_DIR / split / "fake")

print("\nDiagnostic completed.")
