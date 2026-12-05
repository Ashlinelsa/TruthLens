
import json
from pathlib import Path

import matplotlib.pyplot as plt


# Configuration
HISTORY_PATH = Path("reports/training_history_test.json")
OUTPUT_DIR = Path("reports")


def plot_training_history():

    print("=" * 50)
    print("TruthLens AI - Training Visualization")
    print("=" * 50)

    if not HISTORY_PATH.exists():
        print("[ERROR] Training history file not found.")
        return

    with open(HISTORY_PATH, "r") as file:
        history = json.load(file)

    epochs = range(1, len(history["train_loss"]) + 1)

    if len(history["train_loss"]) == 0:
        print("[ERROR] No training history available.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Accuracy graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        marker="o",
        label="Validation Accuracy"
    )

    plt.title("TruthLens AI - Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    accuracy_path = OUTPUT_DIR / "training_accuracy.png"

    plt.savefig(accuracy_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Loss graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss"
    )

    plt.title("TruthLens AI - Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    loss_path = OUTPUT_DIR / "training_loss.png"

    plt.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nGraphs generated successfully!")
    print("Accuracy graph:", accuracy_path)
    print("Loss graph:", loss_path)


if __name__ == "__main__":
    plot_training_history()
