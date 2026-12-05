
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

V1_HISTORY = (
    PROJECT_ROOT / "reports"
    / "pretrained_visual_training_history_stratified_v1.json"
)

V2_HISTORY = (
    PROJECT_ROOT / "reports"
    / "pretrained_visual_training_history_stratified_v2.json"
)

REPORT_PATH = (
    PROJECT_ROOT / "reports"
    / "visual_training_v1_v2_comparison.txt"
)


def load_history(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_best_epoch(history, metric, direction):

    values = history[metric]

    if direction == "lower":
        index = min(range(len(values)), key=values.__getitem__)
    else:
        index = max(range(len(values)), key=values.__getitem__)

    return index + 1, values[index]


def main():

    print("=" * 65)
    print("TruthLens AI - V1 vs V2 Training Comparison")
    print("=" * 65)

    v1 = load_history(V1_HISTORY)
    v2 = load_history(V2_HISTORY)

    metrics = [
        ("train_loss", "Training Loss", "lower"),
        ("train_accuracy", "Training Accuracy (%)", "higher"),
        ("val_loss", "Validation Loss", "lower"),
        ("val_accuracy", "Validation Accuracy (%)", "higher")
    ]

    lines = []

    lines.append("TRUTHLENS AI - V1 VS V2 TRAINING COMPARISON")
    lines.append("=" * 65)

    lines.append("\nMODEL CONFIGURATION")
    lines.append("-" * 65)
    lines.append("Architecture: ResNet18")
    lines.append("Pretrained weights: ImageNet")
    lines.append("Trainable parameters: 1,026")
    lines.append("Dataset: Stratified video-level split")
    lines.append("Training videos: 140")
    lines.append("Validation videos: 30")
    lines.append("Reserved test videos: 30")

    lines.append("\nTRAINING EPOCHS")
    lines.append("-" * 65)
    lines.append(f"V1 epochs completed: {len(v1['train_loss'])}")
    lines.append(f"V2 epochs completed: {len(v2['train_loss'])}")

    lines.append("\nBEST METRIC COMPARISON")
    lines.append("-" * 65)

    header = (
        f"{'Metric':<28}"
        f"{'V1':<15}"
        f"{'V2':<15}"
    )

    lines.append(header)
    lines.append("-" * 65)

    print("\nBEST METRIC COMPARISON")
    print("-" * 65)
    print(header)
    print("-" * 65)

    for key, label, direction in metrics:

        v1_epoch, v1_value = get_best_epoch(v1, key, direction)
        v2_epoch, v2_value = get_best_epoch(v2, key, direction)

        if "accuracy" in key:
            v1_text = f"{v1_value:.2f}% (E{v1_epoch})"
            v2_text = f"{v2_value:.2f}% (E{v2_epoch})"
        else:
            v1_text = f"{v1_value:.4f} (E{v1_epoch})"
            v2_text = f"{v2_value:.4f} (E{v2_epoch})"

        row = f"{label:<28}{v1_text:<15}{v2_text:<15}"

        lines.append(row)
        print(row)

    lines.append("\nVALIDATION THRESHOLD EXPERIMENTS")
    lines.append("-" * 65)
    lines.append(
        "V1 best validation threshold: 0.30"
    )
    lines.append(
        "V1 best validation F1-score: 0.7097"
    )
    lines.append(
        "V2 best validation threshold: 0.40"
    )
    lines.append(
        "V2 best validation F1-score: 0.7059"
    )

    lines.append("\nV2 EARLY STOPPING")
    lines.append("-" * 65)
    lines.append("Maximum epochs: 15")
    lines.append("Patience: 4")
    lines.append("Actual epochs completed: 5")
    lines.append("Best validation-loss epoch: 1")
    lines.append("Best validation loss: 0.5838")

    lines.append("\nOBSERVATIONS")
    lines.append("-" * 65)
    lines.append(
        "1. V2 training loss decreased throughout training."
    )
    lines.append(
        "2. V2 validation loss was lowest at epoch 1."
    )
    lines.append(
        "3. V2 early stopping prevented additional training."
    )
    lines.append(
        "4. V1 achieved slightly higher best validation accuracy."
    )
    lines.append(
        "5. V1 and V2 achieved similar best validation F1-scores "
        "in their separate threshold experiments."
    )
    lines.append(
        "6. Neither model can be declared superior from these "
        "small validation results alone."
    )

    lines.append("\nEXPERIMENT LIMITATIONS")
    lines.append("-" * 65)
    lines.append("The validation set contains only 30 videos.")
    lines.append(
        "The models use different checkpoint-selection procedures."
    )
    lines.append(
        "Threshold results are validation-only, not independent "
        "test results."
    )
    lines.append(
        "Further manipulation-specific model development is needed."
    )

    lines.append("\nCONCLUSION")
    lines.append("-" * 65)
    lines.append(
        "V2 demonstrates successful implementation of deterministic "
        "training and early stopping. However, it does not establish "
        "a clear performance improvement over V1."
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("\nComparison report saved:")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
