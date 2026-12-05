
import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent)
)

from multimodal_fusion.fusion_engine import TruthLensFusionEngine
from explainable_ai.explanation_engine import TruthLensExplanationEngine


def main():

    print("=" * 50)
    print("TruthLens AI - Explanation Report")
    print("=" * 50)

    # Sample modality predictions for testing
    visual = {
        "prediction": 1,
        "confidence": 0.90
    }

    audio = {
        "prediction": 1,
        "confidence": 0.85
    }

    text = {
        "prediction": 0,
        "confidence": 0.70
    }

    # Initialize engines
    fusion_engine = TruthLensFusionEngine()
    explanation_engine = TruthLensExplanationEngine()

    # Generate fusion results
    fusion_result = fusion_engine.fuse_predictions(
        visual,
        audio,
        None
    )

    consistency_result = fusion_engine.detect_inconsistencies(
        visual,
        audio,
        text
    )

    # Generate explanations
    explanations = explanation_engine.generate_explanation(
        visual,
        audio,
        text,
        fusion_result,
        consistency_result
    )

    # Prepare report
    report = []

    report.append("=" * 50)
    report.append("TRUTHLENS AI - ANALYSIS REPORT")
    report.append("=" * 50)

    report.append("\nOVERALL ASSESSMENT")
    report.append(fusion_result["assessment"])

    report.append(
        f"\nExperimental suspiciousness score: "
        f"{fusion_result['fake_score'] * 100:.2f}% "
        "(not a calibrated probability)"
    )

    report.append(
        "Modalities used in fusion: "
        + ", ".join(fusion_result["modalities_used"])
    )
    report.append(
        "Calculation: normalized weighted mean of the available modality "
        "Fake scores."
    )

    calculation_terms = [
        (
            f"({component['effective_weight']:.6f} × "
            f"{component['fake_score']:.6f})"
        )
        for component in fusion_result["score_calculation"]["components"]
    ]
    report.append(
        " + ".join(calculation_terms)
        + f" = {fusion_result['fake_score']:.4f}"
    )

    report.append("\nMODALITY RESULTS")

    for modality, result in fusion_result["modalities"].items():

        report.append(
            f"\n{modality.upper()}"
        )

        report.append(
            f"Prediction: {result['prediction']}"
        )

        report.append(
            f"Raw model confidence score: {result['confidence']}"
        )

    report.append("\nTEXT ANALYSIS (SEPARATE LINGUISTIC-RISK SIGNAL)")
    report.append(
        "Text is excluded from manipulation fusion because linguistic "
        "risk is not a deepfake probability."
    )
    if text.get("fake_probability") is not None:
        report.append(
            "Linguistic Risk Score: "
            f"{text['fake_probability'] * 100:.2f}%"
        )
    else:
        report.append(
            "Linguistic Risk Score: unavailable in this report input."
        )

    report.append("\nCONSISTENCY ANALYSIS")

    report.append(
        consistency_result["summary"]
    )

    for detail in consistency_result["details"][1:]:
        report.append(f"- {detail}")

    report.append("\nEXPLANATIONS")

    for index, explanation in enumerate(
        explanations,
        start=1
    ):
        report.append(
            f"{index}. {explanation}"
        )

    report.append("\n" + "=" * 50)
    report.append(
        "This report contains experimental AI assessments."
    )
    report.append(
        "It does not establish whether a video or claim is true."
    )
    report.append("=" * 50)

    # Save report
    report_directory = Path("reports")
    report_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        report_directory / "truthlens_analysis_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\n".join(report))

    print(
        f"\n[INFO] Report saved: {report_path}"
    )


if __name__ == "__main__":
    main()
