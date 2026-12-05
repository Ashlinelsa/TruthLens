
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

df = pd.read_csv(REPORTS / "modality_comparison.csv")

models = df["Modality"]
metrics = ["Accuracy", "Precision", "Recall", "F1"]

x = range(len(models))
width = 0.18

plt.figure(figsize=(10, 6))

for i, metric in enumerate(metrics):
    positions = [p + (i - 1.5) * width for p in x]
    plt.bar(
        positions,
        df[metric],
        width=width,
        label=metric
    )

plt.xticks(list(x), models)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.xlabel("Modality")
plt.title("TruthLens AI - Model Performance Comparison")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

output = REPORTS / "model_performance_comparison.png"
plt.savefig(output, dpi=300)
plt.show()

print("Chart saved at:", output)
