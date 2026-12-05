
class TruthLensExplanationEngine:
    """
    Generates human-readable explanations
    from visual, audio, text and fusion assessments.
    """

    def generate_explanation(
        self,
        visual,
        audio,
        text,
        fusion_result,
        consistency_result
    ):

        explanations = []

        for name, result in (("Visual", visual), ("Audio", audio)):
            if result is None:
                explanations.append(f"{name} analysis is unavailable.")
                continue

            evidence = consistency_result.get(
                "modality_evidence",
                {}
            ).get(name.lower(), {})
            score = result.get("fake_probability")
            if score is None:
                score = evidence.get("fake_score")

            label = (
                result.get("label")
                or evidence.get("prediction")
            )
            if score is not None:
                strength_note = ""
                if evidence.get("evidence_strength") == "near-neutral":
                    strength_note = (
                        f" Its score is near-neutral, not strong "
                        f"{name.lower()} evidence."
                    )
                explanations.append(
                    f"{name} model predicted {label or 'a class'} with "
                    f"a raw Fake score of {score * 100:.2f}%."
                    f"{strength_note}"
                )
            elif label:
                explanations.append(
                    f"{name} model returned the category {label}; "
                    "its Fake score is unavailable."
                )
            else:
                explanations.append(
                    f"{name} model output is incomplete."
                )

        if text is None:
            explanations.append(
                "Text analysis is unavailable or skipped; no linguistic "
                "risk score is available."
            )
        else:
            linguistic_risk = text.get("fake_probability")
            label = text.get("label", "result available")
            if linguistic_risk is None:
                explanations.append(
                    f"Text branch returned {label}; it provides no "
                    "classifiable linguistic-risk score and is excluded "
                    "from manipulation fusion."
                )
            else:
                explanations.append(
                    f"Text branch reported a Linguistic Risk Score of "
                    f"{linguistic_risk * 100:.2f}% ({label}). This score "
                    "measures transcript patterns, not deepfake "
                    "probability, and is excluded from manipulation fusion."
                )

        calculation = fusion_result.get("score_calculation", {})
        components = calculation.get("components", [])
        if components:
            formula = " + ".join(
                (
                    f"({component['effective_weight']:.6f} × "
                    f"{component['fake_score']:.6f})"
                )
                for component in components
            )
            explanations.append(
                "The experimental fusion score is the normalized weighted "
                "mean of the included modality Fake scores: "
                f"{formula} = {fusion_result['fake_score']:.4f} "
                f"({fusion_result['fake_score'] * 100:.2f}%). It is not a "
                "calibrated probability."
            )
        else:
            explanations.append(
                "The experimental fusion score is unavailable or its "
                "calculation details were not provided."
            )

        explanations.append(
            f"Overall assessment: {fusion_result['assessment']} "
            f"({fusion_result.get('confidence_level', 'indication unavailable')})."
        )

        summary = consistency_result.get("summary")
        if summary:
            explanations.append(summary)
        else:
            explanations.append(
                "Modality consistency could not be summarized."
            )

        explanations.append(
            "This is an AI-generated assessment, "
            "not definitive proof of authenticity, manipulation, "
            "or misinformation."
        )

        return explanations


if __name__ == "__main__":

    engine = TruthLensExplanationEngine()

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

    fusion_result = {
        "assessment": "Suspicious",
        "fake_score": 0.7325
    }

    consistency_result = {
        "inconsistency_detected": True,
        "details": [
            "Audio and text assessments disagree.",
            "Visual and text assessments disagree."
        ]
    }

    explanations = engine.generate_explanation(
        visual,
        audio,
        text,
        fusion_result,
        consistency_result
    )

    print("=" * 50)
    print("TruthLens AI - Explanation Engine")
    print("=" * 50)

    print("\nGenerated Explanations:\n")

    for index, explanation in enumerate(
        explanations,
        start=1
    ):
        print(f"{index}. {explanation}")

    print("\nExplanation engine initialized successfully!")
