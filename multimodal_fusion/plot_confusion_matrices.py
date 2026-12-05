
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

files = {
    "Visual Model": (
        "visual_test_predictions_stratified_v2.csv",
        "predicted_label"
    ),
    "Audio Model": (
        "audio_test_predictions.csv",
        "predicted_label"
    ),
    "Text Model": (
        "text_test_predictions.csv",
        "predicted_label"
    ),
    "Multimodal Fusion": (
        "multimodal_fusion_predictions.csv",
        "fusion_predicted_label"
    )
}

fig, axes = plt.subplots(2, 2, figsize=(14, 13))
axes = axes.flatten()

for ax, (name, (filename, prediction_column)) in zip(axes, files.items()):

    df = pd.read_csv(REPORTS / filename)

    y_true = df["actual_label"]
    y_pred = df[prediction_column]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Real", "Fake"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(name, fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

fig.suptitle(
    "TruthLens AI - Confusion Matrix Comparison",
    fontsize=17,
    y=0.98
)

plt.subplots_adjust(
    hspace=0.55,
    wspace=0.35,
    top=0.90,
    bottom=0.08
)

output = REPORTS / "confusion_matrices_comparison.png"

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()

print("Confusion matrices generated successfully!")
print("Saved at:", output)
