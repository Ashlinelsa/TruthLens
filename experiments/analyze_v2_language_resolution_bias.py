
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_FILE = (
    PROJECT_ROOT / "reports"
    / "v2_language_performance_details.csv"
)

RESOLUTION_FILE = (
    PROJECT_ROOT / "reports"
    / "test_resolution_details.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT / "reports"
    / "v2_language_resolution_details.csv"
)

OUTPUT_REPORT = (
    PROJECT_ROOT / "reports"
    / "v2_language_resolution_analysis.txt"
)


def main():

    print("=" * 70)
    print("TRUTHLENS AI - LANGUAGE AND RESOLUTION ERROR ANALYSIS")
    print("=" * 70)

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(PREDICTIONS_FILE)

    if not RESOLUTION_FILE.exists():
        raise FileNotFoundError(RESOLUTION_FILE)

    predictions = pd.read_csv(PREDICTIONS_FILE)
    resolution = pd.read_csv(RESOLUTION_FILE)

    prediction_required = {
        "video", "language", "actual",
        "predicted", "fake_probability", "frames"
    }

    resolution_required = {
        "video", "label", "width",
        "height", "resolution_pixels"
    }

    if not prediction_required.issubset(predictions.columns):
        raise ValueError("Prediction CSV has unexpected columns.")

    if not resolution_required.issubset(resolution.columns):
        raise ValueError("Resolution CSV has unexpected columns.")

    # Normalize video names to remove file extensions.

    predictions["video_key"] = (
        predictions["video"]
        .astype(str)
        .map(lambda x: Path(x).stem.lower())
    )

    resolution["video_key"] = (
        resolution["video"]
        .astype(str)
        .map(lambda x: Path(x).stem.lower())
    )

    if predictions["video_key"].duplicated().any():
        raise ValueError("Duplicate prediction video names.")

    if resolution["video_key"].duplicated().any():
        raise ValueError("Duplicate resolution video names.")

    # Join predictions with original video metadata.

    df = predictions.merge(
        resolution[
            [
                "video_key",
                "label",
                "width",
                "height",
                "resolution_pixels"
            ]
        ],
        on="video_key",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    missing = df[df["_merge"] != "both"]

    if not missing.empty:
        raise ValueError(
            "Some videos could not be matched:\n"
            + missing["video"].to_string(index=False)
        )

    df.drop(columns=["_merge"], inplace=True)

    if len(df) != 30:
        raise ValueError(
            f"Expected 30 test videos, found {len(df)}."
        )

    df["correct"] = (
        df["actual"] == df["predicted"]
    ).astype(int)

    df["error_type"] = df.apply(
        lambda row: (
            "Correct"
            if row["correct"] == 1
            else (
                "False Positive"
                if row["actual"] == 0
                else "False Negative"
            )
        ),
        axis=1
    )

    # Use the test-set median as a descriptive resolution boundary.
    # This is not a model threshold.

    median_resolution = df["resolution_pixels"].median()

    df["resolution_group"] = df[
        "resolution_pixels"
    ].apply(
        lambda value: (
            "Lower resolution"
            if value <= median_resolution
            else "Higher resolution"
        )
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8"
    )

    lines = [
        "TRUTHLENS AI - LANGUAGE AND RESOLUTION ERROR ANALYSIS",
        "=" * 70,
        "",
        "Model: pretrained_visual_model_stratified_v2.pth",
        "Dataset: Reserved test set",
        "Prediction source: Existing V2 predictions",
        "Resolution source: Original test video metadata",
        "Retraining: No",
        "Threshold changes: None",
        "",
        f"Total videos analyzed: {len(df)}",
        f"Median pixel resolution: {median_resolution:.0f}",
        "",
        "OVERALL RESOLUTION GROUP PERFORMANCE",
        "-" * 70
    ]

    for group in ["Lower resolution", "Higher resolution"]:

        subset = df[df["resolution_group"] == group]

        if subset.empty:
            continue

        accuracy = subset["correct"].mean() * 100

        lines.extend([
            "",
            group,
            f"Videos: {len(subset)}",
            f"Correct predictions: {subset['correct'].sum()}",
            f"Incorrect predictions: {(1 - subset['correct']).sum()}",
            f"Accuracy: {accuracy:.2f}%",
            f"Mean pixel resolution: "
            f"{subset['resolution_pixels'].mean():.0f}",
            f"Median pixel resolution: "
            f"{subset['resolution_pixels'].median():.0f}"
        ])

    lines.extend([
        "",
        "LANGUAGE AND RESOLUTION GROUP PERFORMANCE",
        "-" * 70
    ])

    for language in sorted(df["language"].unique()):

        language_df = df[df["language"] == language]

        lines.extend([
            "",
            language.upper(),
            f"Total videos: {len(language_df)}"
        ])

        for group in ["Lower resolution", "Higher resolution"]:

            subset = language_df[
                language_df["resolution_group"] == group
            ]

            if subset.empty:
                lines.append(
                    f"{group}: No videos"
                )
                continue

            accuracy = subset["correct"].mean() * 100

            lines.extend([
                f"{group}:",
                f"  Videos: {len(subset)}",
                f"  Correct: {subset['correct'].sum()}",
                f"  Incorrect: {(1 - subset['correct']).sum()}",
                f"  Accuracy: {accuracy:.2f}%"
            ])

    lines.extend([
        "",
        "ERROR ANALYSIS BY RESOLUTION",
        "-" * 70
    ])

    for error_type in [
        "Correct",
        "False Positive",
        "False Negative"
    ]:

        subset = df[df["error_type"] == error_type]

        if subset.empty:
            continue

        lines.extend([
            "",
            error_type,
            f"Video count: {len(subset)}",
            f"Mean pixel resolution: "
            f"{subset['resolution_pixels'].mean():.0f}",
            f"Median pixel resolution: "
            f"{subset['resolution_pixels'].median():.0f}",
            f"Languages: "
            f"{subset['language'].value_counts().to_dict()}"
        ])

    lines.extend([
        "",
        "LANGUAGE-WISE RESOLUTION DISTRIBUTION",
        "-" * 70
    ])

    for language in sorted(df["language"].unique()):

        subset = df[df["language"] == language]

        lines.extend([
            "",
            language.upper(),
            f"Mean pixel resolution: "
            f"{subset['resolution_pixels'].mean():.0f}",
            f"Median pixel resolution: "
            f"{subset['resolution_pixels'].median():.0f}",
            f"Minimum pixel resolution: "
            f"{subset['resolution_pixels'].min():.0f}",
            f"Maximum pixel resolution: "
            f"{subset['resolution_pixels'].max():.0f}"
        ])

    lines.extend([
        "",
        "LIMITATIONS",
        "-" * 70,
        "This analysis uses only 30 reserved test videos.",
        "Resolution groups are defined using the test-set median.",
        "Language and resolution may be associated with other",
        "dataset characteristics, including manipulation methods,",
        "compression, video sources and visual content.",
        "Small subgroup counts make accuracy estimates unstable.",
        "Observed associations do not establish causation.",
        "This analysis does not prove that the model relies on",
        "resolution or language.",
        "",
        "No retraining or threshold tuning was performed."
    ])

    report = "\n".join(lines)

    OUTPUT_REPORT.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)

    print("\nDetailed combined CSV:", OUTPUT_CSV)
    print("Analysis report:", OUTPUT_REPORT)

    print("\nLanguage and resolution analysis completed.")


if __name__ == "__main__":
    main()
