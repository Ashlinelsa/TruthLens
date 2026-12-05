
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "reports"
    / "test_resolution_details.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "reports"
    / "test_resolution_matched_pairs.csv"
)

REPORT_FILE = (
    PROJECT_ROOT / "reports"
    / "test_resolution_matching_report.txt"
)

MAX_RELATIVE_DIFFERENCE = 0.10

INVALID_COST = 1_000_000.0


def main():

    print("=" * 65)
    print("TRUTHLENS AI - OPTIMAL TEST RESOLUTION MATCHING")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = {
        "video",
        "label",
        "width",
        "height",
        "resolution_pixels"
    }

    if not required.issubset(df.columns):
        raise ValueError("Input CSV is missing required columns.")

    df["label"] = (
        df["label"].astype(str).str.strip().str.lower()
    )

    if not set(df["label"]).issubset({"real", "fake"}):
        raise ValueError("Unexpected class labels.")

    if df["video"].duplicated().any():
        raise ValueError("Duplicate video names detected.")

    numeric_columns = [
        "width",
        "height",
        "resolution_pixels"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    if df[numeric_columns].isnull().any().any():
        raise ValueError("Missing resolution values detected.")

    if (df[numeric_columns] <= 0).any().any():
        raise ValueError("Resolution values must be positive.")

    real = (
        df[df["label"] == "real"]
        .sort_values("video")
        .reset_index(drop=True)
    )

    fake = (
        df[df["label"] == "fake"]
        .sort_values("video")
        .reset_index(drop=True)
    )

    number_real = len(real)
    number_fake = len(fake)

    print("\nOriginal test videos:")
    print("Real:", number_real)
    print("Fake:", number_fake)

    if number_real != 15 or number_fake != 15:
        raise ValueError(
            "Expected exactly 15 Real and 15 Fake videos."
        )

    real_pixels = real["resolution_pixels"].to_numpy(
        dtype=float
    )

    fake_pixels = fake["resolution_pixels"].to_numpy(
        dtype=float
    )

    # A sufficiently large unmatched penalty prioritizes
    # the maximum number of valid pairs.
    unmatched_cost = number_real + 1.0

    # Create a writable cost matrix.
    # Fake columns represent actual matches.
    # Dummy columns represent unmatched Real videos.

    cost_matrix = np.full(
        (number_real, number_fake + number_real),
        unmatched_cost,
        dtype=float
    )

    # Calculate Real/Fake resolution differences.

    for i in range(number_real):

        for j in range(number_fake):

            relative_difference = (
                abs(real_pixels[i] - fake_pixels[j])
                / max(real_pixels[i], fake_pixels[j])
            )

            if relative_difference <= MAX_RELATIVE_DIFFERENCE:
                cost_matrix[i, j] = relative_difference
            else:
                cost_matrix[i, j] = INVALID_COST

    # Hungarian algorithm:
    # Maximize valid matches, then minimize total difference.

    row_indices, column_indices = linear_sum_assignment(
        cost_matrix
    )

    matched_pairs = []
    unmatched_real = []
    matched_fake_indices = set()

    for row_index, column_index in zip(
        row_indices,
        column_indices
    ):

        real_row = real.iloc[row_index]

        # Dummy column means unmatched Real video.
        if column_index >= number_fake:
            unmatched_real.append(real_row["video"])
            continue

        if cost_matrix[row_index, column_index] >= INVALID_COST:
            unmatched_real.append(real_row["video"])
            continue

        fake_row = fake.iloc[column_index]

        matched_fake_indices.add(column_index)

        real_resolution = float(
            real_row["resolution_pixels"]
        )

        fake_resolution = float(
            fake_row["resolution_pixels"]
        )

        difference = (
            abs(real_resolution - fake_resolution)
            / max(real_resolution, fake_resolution)
        )

        matched_pairs.append({
            "real_video": real_row["video"],
            "fake_video": fake_row["video"],
            "real_width": int(real_row["width"]),
            "real_height": int(real_row["height"]),
            "fake_width": int(fake_row["width"]),
            "fake_height": int(fake_row["height"]),
            "real_pixels": int(real_resolution),
            "fake_pixels": int(fake_resolution),
            "relative_difference": difference
        })

    unmatched_fake = [
        fake.iloc[index]["video"]
        for index in range(number_fake)
        if index not in matched_fake_indices
    ]

    pairs_df = pd.DataFrame(
        matched_pairs,
        columns=[
            "real_video",
            "fake_video",
            "real_width",
            "real_height",
            "fake_width",
            "fake_height",
            "real_pixels",
            "fake_pixels",
            "relative_difference"
        ]
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pairs_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    if len(pairs_df) > 0:

        mean_difference = (
            pairs_df["relative_difference"].mean() * 100
        )

        max_difference = (
            pairs_df["relative_difference"].max() * 100
        )

        total_difference = (
            pairs_df["relative_difference"].sum() * 100
        )

    else:

        mean_difference = 0.0
        max_difference = 0.0
        total_difference = 0.0

    lines = [
        "TRUTHLENS AI - OPTIMAL TEST RESOLUTION MATCHING",
        "=" * 65,
        "",
        "Matching algorithm: Hungarian algorithm",
        "Strategy: Maximum valid pairs, then minimum total difference",
        f"Maximum relative difference: "
        f"{MAX_RELATIVE_DIFFERENCE * 100:.1f}%",
        "",
        f"Original Real videos: {number_real}",
        f"Original Fake videos: {number_fake}",
        f"Matched pairs: {len(pairs_df)}",
        f"Matched Real videos: {len(pairs_df)}",
        f"Matched Fake videos: {len(pairs_df)}",
        f"Unmatched Real videos: {len(unmatched_real)}",
        f"Unmatched Fake videos: {len(unmatched_fake)}",
        "",
        f"Mean resolution difference: {mean_difference:.2f}%",
        f"Maximum resolution difference: {max_difference:.2f}%",
        f"Total resolution difference: {total_difference:.2f}%",
        "",
        "MATCHED PAIRS",
        "-" * 65
    ]

    for index, row in pairs_df.iterrows():

        lines.append(
            f"{index + 1}. "
            f"Real: {row['real_video']} | "
            f"Fake: {row['fake_video']} | "
            f"Difference: "
            f"{row['relative_difference'] * 100:.2f}%"
        )

    lines.extend([
        "",
        "UNMATCHED REAL VIDEOS",
        "-" * 65
    ])

    lines.extend(unmatched_real or ["None"])

    lines.extend([
        "",
        "UNMATCHED FAKE VIDEOS",
        "-" * 65
    ])

    lines.extend(unmatched_fake or ["None"])

    lines.extend([
        "",
        "LIMITATIONS",
        "-" * 65,
        "Matching is based only on original pixel resolution.",
        "It does not control for aspect ratio, language, compression,",
        "identity, duration, or other dataset differences.",
        "",
        "The matched subset is smaller than the original test set.",
        "Its results must be interpreted cautiously.",
        "",
        "This experiment is diagnostic only.",
        "Do not use it to tune model weights or thresholds."
    ])

    report = "\n".join(lines)

    REPORT_FILE.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)

    print("\nMatched-pair CSV:", OUTPUT_FILE)
    print("Report saved:", REPORT_FILE)

    print("\nOptimal resolution matching completed.")


if __name__ == "__main__":
    main()
