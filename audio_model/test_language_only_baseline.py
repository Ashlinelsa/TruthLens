
import csv
from pathlib import Path

from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT_DIR / "reports" / "audio_dataset_manifest.csv"


def load_language_data(split):

    languages = []
    labels = []

    with open(MANIFEST, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["split"].lower() != split:
                continue

            language = row["video_id"].split("_")[0].lower()

            languages.append([language])
            labels.append(0 if row["label"].lower() == "real" else 1)

    return languages, labels


print("=" * 60)
print("TRUTHLENS AI - LANGUAGE-ONLY BASELINE")
print("=" * 60)

X_train, y_train = load_language_data("train")
X_val, y_val = load_language_data("val")

print("\nTraining samples:", len(y_train))
print("Validation samples:", len(y_val))

model = make_pipeline(
    OneHotEncoder(handle_unknown="ignore"),
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
)

print("\nTraining language-only classifier...")
model.fit(X_train, y_train)

train_predictions = model.predict(X_train)
val_predictions = model.predict(X_val)

print("\nTRAINING RESULTS")
print("-" * 40)
print(
    "Accuracy:",
    round(accuracy_score(y_train, train_predictions), 4)
)

print("\nVALIDATION RESULTS")
print("-" * 40)
print(
    "Accuracy:",
    round(accuracy_score(y_val, val_predictions), 4)
)

print("\nValidation confusion matrix")
print(confusion_matrix(y_val, val_predictions))

print("\nValidation classification report")
print(
    classification_report(
        y_val,
        val_predictions,
        target_names=["Real", "Fake"],
        zero_division=0
    )
)

print("\nLanguage-only baseline completed.")
