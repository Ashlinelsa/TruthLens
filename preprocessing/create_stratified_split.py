
import csv
from collections import defaultdict
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = PROJECT_ROOT / "reports" / "dataset_split_original.csv"
OUTPUT_CSV = PROJECT_ROOT / "reports" / "dataset_split_stratified.csv"

RANDOM_STATE = 42


def main():
    print("=" * 65)
    print("TruthLens AI - Stratified Video Dataset Split")
    print("=" * 65)

    with open(INPUT_CSV, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not rows:
        raise RuntimeError("No videos found in the original CSV.")

    # Create combined language-class groups.
    strata = []

    for row in rows:
        language = row["video_id"].split("_")[0].lower()
        label = row["label"].strip()

        if label not in {"0", "1"}:
            raise ValueError(f"Unexpected label: {label}")

        strata.append(f"{language}_{label}")

    if len(set(strata)) < 2:
        raise RuntimeError("Not enough groups for stratified splitting.")

    print("\nTotal videos:", len(rows))

    # First split: 70% training, 30% temporary.
    train_rows, temporary_rows = train_test_split(
        rows,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=strata
    )

    # Second split: temporary data divided equally.
    temporary_strata = [
        f"{row['video_id'].split('_')[0].lower()}_{row['label'].strip()}"
        for row in temporary_rows
    ]

    val_rows, test_rows = train_test_split(
        temporary_rows,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temporary_strata
    )

    # Verify that no video occurs in multiple splits.
    train_ids = {row["video_id"] for row in train_rows}
    val_ids = {row["video_id"] for row in val_rows}
    test_ids = {row["video_id"] for row in test_rows}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    assert len(train_ids | val_ids | test_ids) == len(rows)

    # Assign new split names.
    for row in train_rows:
        row["split"] = "train"

    for row in val_rows:
        row["split"] = "val"

    for row in test_rows:
        row["split"] = "test"

    # Save the new CSV without changing the original.
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_rows + val_rows + test_rows)

    # Print language and class distribution.
    counts = defaultdict(int)

    for row in train_rows + val_rows + test_rows:
        language = row["video_id"].split("_")[0].lower()
        label = "Real" if row["label"].strip() == "0" else "Fake"
        counts[(row["split"], language, label)] += 1

    print("\nLANGUAGE AND CLASS DISTRIBUTION")
    print("-" * 65)

    for split in ["train", "val", "test"]:
        print(f"\n{split.upper()} SET")
        print(f"{'Language':<15}{'Real':<12}{'Fake':<12}{'Total':<12}")

        for language in ["arabic", "english", "german", "hindi"]:
            real = counts[(split, language, "Real")]
            fake = counts[(split, language, "Fake")]

            print(
                f"{language:<15}{real:<12}{fake:<12}{real + fake:<12}"
            )

        total_real = sum(
            counts[(split, language, "Real")]
            for language in ["arabic", "english", "german", "hindi"]
        )

        total_fake = sum(
            counts[(split, language, "Fake")]
            for language in ["arabic", "english", "german", "hindi"]
        )

        print(
            f"{'TOTAL':<15}{total_real:<12}"
            f"{total_fake:<12}{total_real + total_fake:<12}"
        )

    print("\nVIDEO LEAKAGE CHECK: PASSED")
    print("Training videos:", len(train_rows))
    print("Validation videos:", len(val_rows))
    print("Testing videos:", len(test_rows))

    print("\nNew split saved to:")
    print(OUTPUT_CSV)

    print("\nOriginal split remains unchanged.")


if __name__ == "__main__":
    main()
