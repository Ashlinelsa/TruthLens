
from pathlib import Path
import csv
from collections import defaultdict

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "reports"

INPUT_FILE = REPORT_DIR / "dataset_duration_details.csv"
OUTPUT_CSV = REPORT_DIR / "dataset_duration_distribution.csv"
OUTPUT_TXT = REPORT_DIR / "dataset_duration_distribution.txt"

DURATION_RANGES = [
    ("Under 5 sec", 0, 5),
    ("5-10 sec", 5, 10),
    ("10-15 sec", 10, 15),
    ("15-20 sec", 15, 20),
    ("20-30 sec", 20, 30),
    ("30-45 sec", 30, 45),
    ("45-60 sec", 45, 60),
    ("60-90 sec", 60, 90),
    ("90 sec and above", 90, float("inf"))
]


def main():
    print("=" * 60)
    print("TRUTHLENS AI - DURATION DISTRIBUTION ANALYSIS")
    print("=" * 60)

    if not INPUT_FILE.exists():
        print("[ERROR] Duration details CSV not found.")
        return

    counts = defaultdict(int)
    totals = defaultdict(int)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            label = row["label"]
            duration = float(row["duration_seconds"])

            for range_name, lower, upper in DURATION_RANGES:
                if lower <= duration < upper:
                    counts[(label, range_name)] += 1
                    totals[label] += 1
                    break

    rows = []

    for range_name, lower, upper in DURATION_RANGES:
        for label in ["Real", "Fake"]:
            count = counts[(label, range_name)]
            total = totals[label]

            percentage = (
                count / total * 100
                if total > 0 else 0
            )

            rows.append({
                "duration_range": range_name,
                "label": label,
                "video_count": count,
                "percentage": round(percentage, 2)
            })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "duration_range",
                "label",
                "video_count",
                "percentage"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "TRUTHLENS AI - DURATION DISTRIBUTION ANALYSIS",
        "=" * 60,
        "",
        f"Real videos analyzed: {totals['Real']}",
        f"Fake videos analyzed: {totals['Fake']}",
        "",
        f"{'Duration Range':<20} {'Real':>10} {'Fake':>10}",
        "-" * 42
    ]

    for range_name, lower, upper in DURATION_RANGES:
        real_count = counts[("Real", range_name)]
        fake_count = counts[("Fake", range_name)]

        lines.append(
            f"{range_name:<20} {real_count:>10} {fake_count:>10}"
        )

    lines.extend([
        "",
        "PERCENTAGE DISTRIBUTION",
        "-" * 42,
        f"{'Duration Range':<20} {'Real %':>10} {'Fake %':>10}"
    ])

    for range_name, lower, upper in DURATION_RANGES:
        real_count = counts[("Real", range_name)]
        fake_count = counts[("Fake", range_name)]

        real_pct = (
            real_count / totals["Real"] * 100
            if totals["Real"] else 0
        )

        fake_pct = (
            fake_count / totals["Fake"] * 100
            if totals["Fake"] else 0
        )

        lines.append(
            f"{range_name:<20} {real_pct:>9.2f}% {fake_pct:>9.2f}%"
        )

    lines.extend([
        "",
        "INTERPRETATION",
        "-" * 42,
        "Compare the Real and Fake percentages across duration ranges.",
        "Large differences may indicate duration-related dataset bias.",
        "Distribution differences do not prove the model uses duration.",
        "Further controlled experiments are required."
    ])

    OUTPUT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "\n".join(lines))

    print("\nCSV saved:", OUTPUT_CSV)
    print("Report saved:", OUTPUT_TXT)
    print("\nAnalysis completed successfully!")


if __name__ == "__main__":
    main()
