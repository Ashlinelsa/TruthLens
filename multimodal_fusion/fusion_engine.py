
class TruthLensFusionEngine:
    """
    Combines visual, audio and text assessments.

    Prediction:
        0 = Real
        1 = Fake

    Confidence:
        A value between 0 and 1.

    Note:
        The final score is an experimental weighted score,
        not a calibrated probability of manipulation.
    """

    ASSESSMENT_THRESHOLD = 0.5
    NEAR_NEUTRAL_MARGIN = 0.05

    def __init__(self):

        self.weights = {
            "visual": 0.40,
            "audio": 0.35,
            "text": 0.25
        }

    def validate_input(self, prediction, confidence):

        if prediction not in (0, 1):
            raise ValueError(
                "Prediction must be 0 (Real) or 1 (Fake)."
            )

        if not isinstance(confidence, (int, float)):
            raise ValueError(
                "Confidence must be numeric."
            )

        if not 0 <= confidence <= 1:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

    def fuse_predictions(self, visual, audio, text):

        modalities = {
            "visual": visual,
            "audio": audio,
            "text": text
        }

        weighted_fake_score = 0.0
        total_weight = 0.0

        details = {}
        calculation_components = []
        skipped_modalities = []

        for name, result in modalities.items():

            if result is None or result.get("confidence") is None:
                skipped_modalities.append(name)
                continue

            prediction = result["prediction"]
            confidence = result["confidence"]

            self.validate_input(
                prediction,
                confidence
            )

            weight = self.weights[name]

            fake_probability = (
                confidence if prediction == 1
                else 1 - confidence
            )

            weighted_fake_score += (
                fake_probability * weight
            )

            total_weight += weight

            details[name] = {
                "prediction": (
                    "Fake" if prediction == 1 else "Real"
                ),
                "confidence": round(float(confidence), 4),
                "fake_score": round(float(fake_probability), 4),
                "weight": weight
            }
            calculation_components.append({
                "modality": name,
                "fake_score": float(fake_probability),
                "configured_weight": weight,
                "effective_weight": None
            })

        if total_weight == 0:
            raise ValueError(
                "No valid modality predictions are available."
            )

        final_score = weighted_fake_score / total_weight
        effective_weights = {
            name: self.weights[name] / total_weight
            for name in details
        }

        for component in calculation_components:
            component["effective_weight"] = effective_weights[
                component["modality"]
            ]

        if final_score >= self.ASSESSMENT_THRESHOLD:
            assessment = "Suspicious"
        else:
            assessment = "Less Suspicious"

        if final_score >= 0.65 or final_score <= 0.35:
            confidence_level = "Stronger indication"
        else:
            confidence_level = "Uncertain indication"

        assessment_basis = (
            "Single-modality assessment based on "
            f"{next(iter(details))}."
            if len(details) == 1
            else (
                "Assessment combines the available modalities: "
                f"{', '.join(details)}."
            )
        )

        return {
            "assessment": assessment,
            "fake_score": round(final_score, 4),
            "real_score": round(1 - final_score, 4),
            "confidence_level": confidence_level,
            "assessment_basis": assessment_basis,
            "modalities_used": list(details.keys()),
            "skipped_modalities": skipped_modalities,
            "effective_weights": effective_weights,
            "decision_threshold": self.ASSESSMENT_THRESHOLD,
            "modalities": details,
            "score_calculation": {
                "method": "normalized_weighted_mean",
                "components": calculation_components,
                "description": (
                    "Sum each available modality's Fake score multiplied "
                    "by its configured weight normalized over available "
                    "modalities."
                )
            },
            "score_description": (
                "Experimental weighted assessment score, "
                "not a calibrated probability."
            )
        }

    def detect_inconsistencies(self, visual, audio, text):

        comparable_modalities = {
            "visual": visual,
            "audio": audio
        }
        modality_evidence = {}
        skipped_modalities = []

        for name, result in comparable_modalities.items():

            if result is None or result.get("confidence") is None:
                skipped_modalities.append(name)
                continue

            prediction = result["prediction"]
            confidence = result["confidence"]
            self.validate_input(prediction, confidence)

            fake_score = (
                float(confidence) if prediction == 1
                else 1 - float(confidence)
            )
            distance_from_neutral = abs(fake_score - 0.5)
            is_near_neutral = (
                distance_from_neutral <= self.NEAR_NEUTRAL_MARGIN
            )

            modality_evidence[name] = {
                "prediction": "Fake" if prediction == 1 else "Real",
                "fake_score": round(fake_score, 4),
                "distance_from_neutral": round(
                    distance_from_neutral,
                    4
                ),
                "evidence_strength": (
                    "near-neutral" if is_near_neutral
                    else "directional"
                )
            }

        if text is None or text.get("confidence") is None:
            skipped_modalities.append("text")
            non_comparable_modalities = {}
        else:
            non_comparable_modalities = {
                "text": (
                    "The text score measures linguistic risk, not visual "
                    "or audio manipulation, so it is not compared with "
                    "Real/Fake modality predictions."
                )
            }

        predictions = {
            name: result["prediction"]
            for name, result in comparable_modalities.items()
            if (
                result is not None
                and result.get("confidence") is not None
            )
        }
        modalities_compared = list(predictions)
        categorical_agreement = None
        strong_agreement = False
        weak_modalities = [
            name
            for name, evidence in modality_evidence.items()
            if evidence["evidence_strength"] == "near-neutral"
        ]

        if len(predictions) < 2:
            categorical_status = "not_comparable"
            agreement_strength = "not_assessable"
            if predictions:
                summary = (
                    "Only one comparable modality is available; "
                    "categorical agreement or disagreement cannot be assessed."
                )
            else:
                summary = (
                    "No comparable visual or audio predictions are available."
                )
        elif len(set(predictions.values())) > 1:
            categorical_status = "disagreement"
            agreement_strength = "categorical_disagreement"
            categorical_agreement = False
            summary = (
                "Visual and audio predictions categorically disagree."
            )
        else:
            categorical_status = "agreement"
            categorical_agreement = True
            strong_agreement = not weak_modalities
            agreement_strength = (
                "strong" if strong_agreement
                else "weak_or_near_neutral"
            )
            shared_prediction = next(iter(predictions.values()))
            if strong_agreement:
                summary = (
                    f"Visual and audio predictions strongly agree on "
                    f"{'Fake' if shared_prediction == 1 else 'Real'}; "
                    "both scores are outside the 45%-55% near-neutral band."
                )
            else:
                weak_names = ", ".join(
                    name.capitalize()
                    for name in weak_modalities
                )
                summary = (
                    f"Visual and audio predictions categorically agree on "
                    f"{'Fake' if shared_prediction == 1 else 'Real'}, but "
                    f"{weak_names} is near-neutral; this is not strong "
                    "agreement across both modalities."
                )

        details = [summary]

        if weak_modalities:
            weak_scores = ", ".join(
                f"{name.capitalize()} "
                f"{modality_evidence[name]['fake_score'] * 100:.2f}%"
                for name in weak_modalities
            )
            details.append(
                f"Near-neutral Fake score(s): {weak_scores}; "
                "near-neutral is a reporting band, not a model "
                "calibration claim."
            )

        if categorical_status == "disagreement":
            details.append(
                ", ".join(
                    f"{name.capitalize()} predicts "
                    f"{modality_evidence[name]['prediction']} "
                    f"(Fake score "
                    f"{modality_evidence[name]['fake_score'] * 100:.2f}%)"
                    for name in modalities_compared
                )
                + "."
            )

        if non_comparable_modalities:
            details.append(non_comparable_modalities["text"])

        if skipped_modalities:
            details.append(
                "Unavailable or skipped comparable modalities: "
                + ", ".join(skipped_modalities)
                + "."
            )

        return {
            "inconsistency_detected": (
                categorical_status == "disagreement"
            ),
            "categorical_status": categorical_status,
            "categorical_agreement": categorical_agreement,
            "agreement_strength": agreement_strength,
            "strong_agreement": strong_agreement,
            "weak_or_near_neutral_modalities": weak_modalities,
            "modality_evidence": modality_evidence,
            "skipped_modalities": skipped_modalities,
            "non_comparable_modalities": non_comparable_modalities,
            "details": details,
            "summary": summary,
            "modalities_compared": modalities_compared
        }

    def generate_report(
        self,
        visual,
        audio,
        text,
        *,
        consistency_text=None
    ):
        """Return fusion results and a separate consistency analysis.

        ``consistency_text`` can carry a displayed linguistic-risk result
        without adding it to the fusion inputs.
        """

        fusion_result = self.fuse_predictions(
            visual,
            audio,
            text
        )

        inconsistency_result = self.detect_inconsistencies(
            visual,
            audio,
            text if consistency_text is None else consistency_text
        )

        return {
            "fusion": fusion_result,
            "consistency_analysis": inconsistency_result
        }


if __name__ == "__main__":

    engine = TruthLensFusionEngine()

    visual_result = {
        "prediction": 1,
        "confidence": 0.90
    }

    audio_result = {
        "prediction": 1,
        "confidence": 0.85
    }

    text_result = {
        "prediction": 0,
        "confidence": 0.70
    }

    report = engine.generate_report(
        visual_result,
        audio_result,
        text_result
    )

    print("=" * 55)
    print("TruthLens AI - Multimodal Fusion Engine")
    print("=" * 55)

    print("\nFusion Results:")

    for key, value in report["fusion"].items():
        print(f"{key}: {value}")

    print("\nConsistency Analysis:")

    for key, value in report["consistency_analysis"].items():
        print(f"{key}: {value}")

    print("\nFusion engine test completed.")
