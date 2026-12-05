
from pathlib import Path
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent

AUDIO_DIR = (
    PROJECT_DIR
    / "datasets"
    / "deepfake-video-9.6k"
    / "processed"
    / "audio"
    / "train"
)


def load_class_features(class_name):

    folder = AUDIO_DIR / class_name
    tensors = []

    for file in sorted(folder.glob("*.pt")):

        tensor = torch.load(
            file,
            map_location="cpu",
            weights_only=True
        ).float()

        tensors.append(tensor)

    return torch.stack(tensors)


print("=" * 60)
print("TRUTHLENS AI - REAL VS FAKE AUDIO COMPARISON")
print("=" * 60)

real = load_class_features("real")
fake = load_class_features("fake")

print("\nTRAINING DATA")
print("Real samples:", len(real))
print("Fake samples:", len(fake))

real_mean = real.mean(dim=0)
fake_mean = fake.mean(dim=0)

difference = torch.abs(real_mean - fake_mean)

real_variation = real.std(dim=0).mean().item()
fake_variation = fake.std(dim=0).mean().item()

mean_difference = difference.mean().item()
max_difference = difference.max().item()

correlation = torch.corrcoef(
    torch.stack([
        real_mean.flatten(),
        fake_mean.flatten()
    ])
)[0, 1].item()

print("\nCLASS PATTERN COMPARISON")
print("-" * 40)

print("Mean absolute difference:", round(mean_difference, 6))
print("Maximum difference:", round(max_difference, 6))
print("Pattern correlation:", round(correlation, 6))

print("\nWITHIN-CLASS VARIATION")
print("-" * 40)

print("Real variation:", round(real_variation, 6))
print("Fake variation:", round(fake_variation, 6))

print("\nDIAGNOSTIC")
print("-" * 40)

if mean_difference < 0.01:
    print("Real and Fake average patterns are extremely similar.")
elif mean_difference < 0.10:
    print("Real and Fake average patterns have small differences.")
else:
    print("Real and Fake average patterns show noticeable differences.")

if correlation > 0.99:
    print("The two average patterns are highly correlated.")
elif correlation > 0.90:
    print("The two average patterns are strongly correlated.")
else:
    print("The two average patterns are less correlated.")

print("\nComparison completed.")
