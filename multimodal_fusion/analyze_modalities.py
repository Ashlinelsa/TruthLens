
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

files = {
    "Visual": REPORTS / "visual_test_predictions_stratified_v2.csv",
    "Audio": REPORTS / "audio_test_predictions.csv",
    "Text": REPORTS / "text_test_predictions.csv",
}

data = {}

for name, path in files.items():
    df = pd.read_csv(path)
    data[name] = df.set_index("video_id")

# Verify matching IDs
common_ids = (
    set(data["Visual"].index)
    & set(data["Audio"].index)
    & set(data["Text"].index)
)

if len(common_ids) != 30:
    raise ValueError(f"Expected 30 common IDs, found {len(common_ids)}")

print("=" * 60)
print("TRUTHLENS AI - MODALITY CONTRIBUTION ANALYSIS")
print("=" * 60)

summary = []

for name, df in data.items():
    aligned = df.loc[sorted(common_ids)]
    y_true = aligned["actual_label"]
    y_pred = aligned["predicted_label"]

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    summary.append({
        "Modality": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

    print(f"\n{name.upper()} MODEL")
    print("-" * 35)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

# Analyze correctness and disagreement
combined = pd.DataFrame(index=sorted(common_ids))

for name, df in data.items():
    aligned = df.loc[combined.index]
    combined[f"{name}_correct"] = (
        aligned["predicted_label"] == aligned["actual_label"]
    )
    combined[f"{name}_prediction"] = aligned["predicted_label"]

print("\n" + "=" * 60)
print("CORRECT PREDICTIONS BY MODALITY")
print("=" * 60)

for name in data:
    correct = int(combined[f"{name}_correct"].sum())
    print(f"{name}: {correct}/30 correct")

print("\n" + "=" * 60)
print("COMBINED CORRECTNESS")
print("=" * 60)

all_correct = combined[
    ["Visual_correct", "Audio_correct", "Text_correct"]
].all(axis=1).sum()

none_correct = (
    ~combined[
        ["Visual_correct", "Audio_correct", "Text_correct"]
    ].any(axis=1)
).sum()

print("All three correct:", int(all_correct), "/ 30")
print("All three incorrect:", int(none_correct), "/ 30")

print("\n" + "=" * 60)
print("PREDICTION AGREEMENT")
print("=" * 60)

all_agree = (
    (
        combined["Visual_prediction"]
        == combined["Audio_prediction"]
    )
    &
    (
        combined["Audio_prediction"]
        == combined["Text_prediction"]
    )
).sum()

print("All three agree:", int(all_agree), "/ 30")

# Save analysis
summary_df = pd.DataFrame(summary)
summary_path = REPORTS / "modality_comparison.csv"
summary_df.to_csv(summary_path, index=False)

print("\nComparison saved:", summary_path)
print("Analysis completed.")
