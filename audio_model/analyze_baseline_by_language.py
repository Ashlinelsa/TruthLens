
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

MANIFEST_PATH = PROJECT_DIR / "reports" / "audio_dataset_manifest.csv"

C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]


def extract_features(feature_path):

    tensor = torch.load(
        feature_path,
        map_location="cpu",
        weights_only=True
    ).float()

    band_means = tensor.mean(dim=-1).flatten()
    band_stds = tensor.std(dim=-1).flatten()

    return torch.cat([band_means, band_stds]).numpy()


def load_split(df, split):

    split_df = df[
        df["split"].astype(str).str.lower() == split
    ].copy()

    features = []
    labels = []
    languages = []

    for _, row in split_df.iterrows():

        feature_path = Path(str(row["feature_path"]))

        if not feature_path.is_absolute():
            feature_path = PROJECT_DIR / feature_path

        if not feature_path.exists():
            raise FileNotFoundError(feature_path)

        features.append(extract_features(feature_path))

        label = str(row["label"]).strip().lower()

        if label == "real":
            labels.append(0)
        elif label == "fake":
            labels.append(1)
        else:
            raise ValueError(f"Unknown label: {label}")

        video_id = str(row["video_id"])
        languages.append(video_id.split("_")[0].lower())

    return (
        np.array(features),
        np.array(labels),
        np.array(languages)
    )


def main():

    print("=" * 60)
    print("TRUTHLENS AI - LOGISTIC REGRESSION BY LANGUAGE")
    print("=" * 60)

    df = pd.read_csv(MANIFEST_PATH)

    X_train, y_train, _ = load_split(df, "train")
    X_val, y_val, val_languages = load_split(df, "val")

    print("\nTraining samples:", len(y_train))
    print("Validation samples:", len(y_val))
    print("Features per sample:", X_train.shape[1])

    # Select C using training data only.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_results = []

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
        cv_results.append((c_value, mean_score))

        print(
            f"C={c_value:<7} "
            f"Mean accuracy={mean_score:.4f}"
        )

    best_c = max(cv_results, key=lambda item: item[1])[0]

    print("\nSelected C:", best_c)

    # Fit final model using training data only.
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

    predictions = final_model.predict(X_val)

    print("\nOVERALL VALIDATION RESULTS")
    print("-" * 45)

    print("Accuracy:", round(
        accuracy_score(y_val, predictions), 4
    ))

    print("Predicted Real:", int(np.sum(predictions == 0)))
    print("Predicted Fake:", int(np.sum(predictions == 1)))

    print("\nLANGUAGE-WISE VALIDATION RESULTS")
    print("=" * 60)

    for language in sorted(set(val_languages)):

        mask = val_languages == language

        actual = y_val[mask]
        predicted = predictions[mask]

        print(f"\nLanguage: {language.upper()}")
        print("Samples:", len(actual))

        print("Accuracy :", round(
            accuracy_score(actual, predicted), 4
        ))

        print("Precision:", round(
            precision_score(actual, predicted, zero_division=0), 4
        ))

        print("Recall   :", round(
            recall_score(actual, predicted, zero_division=0), 4
        ))

        print("F1-score :", round(
            f1_score(actual, predicted, zero_division=0), 4
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(actual, predicted, labels=[0, 1]))

        print(
            "Predicted Real:",
            int(np.sum(predicted == 0))
        )

        print(
            "Predicted Fake:",
            int(np.sum(predicted == 1))
        )

    print("\n" + "=" * 60)
    print("Analysis completed using validation data only.")
    print("The held-out test set was not accessed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
