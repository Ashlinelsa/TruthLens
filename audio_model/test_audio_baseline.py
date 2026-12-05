
from pathlib import Path

import numpy as np
import torch

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

AUDIO_DIR = (
    PROJECT_DIR
    / "datasets"
    / "deepfake-video-9.6k"
    / "processed"
    / "audio"
)

CLASSES = ["real", "fake"]
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]


def load_split(split):

    features = []
    labels = []

    for label, class_name in enumerate(CLASSES):

        folder = AUDIO_DIR / split / class_name

        for file in sorted(folder.glob("*.pt")):

            tensor = torch.load(
                file,
                map_location="cpu",
                weights_only=True
            ).float()

            band_means = tensor.mean(dim=-1).flatten()
            band_stds = tensor.std(dim=-1).flatten()

            sample_features = torch.cat(
                [band_means, band_stds]
            )

            features.append(sample_features.numpy())
            labels.append(label)

    return np.array(features), np.array(labels)


print("=" * 60)
print("TRUTHLENS AI - REGULARIZED AUDIO BASELINE")
print("=" * 60)

X_train, y_train = load_split("train")
X_val, y_val = load_split("val")

print("\nTraining samples:", len(y_train))
print("Validation samples:", len(y_val))
print("Features per sample:", X_train.shape[1])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

print("\nTRAINING-ONLY CROSS-VALIDATION")
print("-" * 45)

for c_value in C_VALUES:

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c_value,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    mean_score = scores.mean()

    results.append((c_value, mean_score))

    print(
        f"C={c_value:<7} "
        f"Fold scores={np.round(scores, 4)} "
        f"Mean={mean_score:.4f}"
    )

best_c = max(results, key=lambda item: item[1])[0]

print("\nSelected regularization value:", best_c)

final_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=best_c,
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
)

final_model.fit(X_train, y_train)

train_predictions = final_model.predict(X_train)
val_predictions = final_model.predict(X_val)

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

print("\nRegularized baseline experiment completed.")
