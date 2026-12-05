import pytest

from explainable_ai.explanation_engine import TruthLensExplanationEngine
from multimodal_fusion.fusion_engine import TruthLensFusionEngine


def _text_result():
    return {
        "prediction": 0,
        "label": "No Misleading Pattern Detected",
        "confidence": 0.5055,
        "fake_probability": 0.4945
    }


def test_near_neutral_audio_is_weak_categorical_agreement_not_strong():
    visual = {"prediction": 1, "confidence": 0.7382}
    audio = {"prediction": 1, "confidence": 0.5087}
    text = _text_result()

    report = TruthLensFusionEngine().generate_report(
        visual,
        audio,
        None,
        consistency_text=text
    )
    fusion = report["fusion"]
    consistency = report["consistency_analysis"]

    assert fusion["fake_score"] == pytest.approx(0.6311)
    assert fusion["modalities_used"] == ["visual", "audio"]
    assert fusion["skipped_modalities"] == ["text"]
    assert consistency["categorical_status"] == "agreement"
    assert consistency["categorical_agreement"] is True
    assert consistency["strong_agreement"] is False
    assert consistency["agreement_strength"] == "weak_or_near_neutral"
    assert consistency["weak_or_near_neutral_modalities"] == ["audio"]
    assert consistency["modality_evidence"]["audio"]["fake_score"] == 0.5087
    assert "text" in consistency["non_comparable_modalities"]

    explanation = " ".join(
        TruthLensExplanationEngine().generate_explanation(
            visual,
            audio,
            text,
            fusion,
            consistency
        )
    )
    assert "50.87%" in explanation
    assert "not strong audio evidence" in explanation
    assert "Linguistic Risk Score of 49.45%" in explanation
    assert "not deepfake probability" in explanation
    assert "normalized weighted mean" in explanation
    assert "not a calibrated probability" in explanation


def test_strong_agreement_requires_both_scores_outside_neutral_band():
    report = TruthLensFusionEngine().generate_report(
        {"prediction": 1, "confidence": 0.80},
        {"prediction": 1, "confidence": 0.75},
        None
    )
    consistency = report["consistency_analysis"]

    assert consistency["categorical_status"] == "agreement"
    assert consistency["strong_agreement"] is True
    assert consistency["agreement_strength"] == "strong"
    assert consistency["weak_or_near_neutral_modalities"] == []


def test_categorical_disagreement_is_not_reported_as_agreement():
    report = TruthLensFusionEngine().generate_report(
        {"prediction": 1, "confidence": 0.80},
        {"prediction": 0, "confidence": 0.80},
        None
    )
    consistency = report["consistency_analysis"]

    assert consistency["categorical_status"] == "disagreement"
    assert consistency["categorical_agreement"] is False
    assert consistency["inconsistency_detected"] is True
    assert consistency["agreement_strength"] == (
        "categorical_disagreement"
    )
    assert "Fake score 20.00%" in consistency["details"][1]


def test_missing_and_non_comparable_modalities_are_reported_separately():
    report = TruthLensFusionEngine().generate_report(
        {"prediction": 1, "confidence": 0.72},
        None,
        None,
        consistency_text=_text_result()
    )
    fusion = report["fusion"]
    consistency = report["consistency_analysis"]

    assert fusion["modalities_used"] == ["visual"]
    assert fusion["skipped_modalities"] == ["audio", "text"]
    assert consistency["categorical_status"] == "not_comparable"
    assert consistency["agreement_strength"] == "not_assessable"
    assert consistency["skipped_modalities"] == ["audio"]
    assert "text" in consistency["non_comparable_modalities"]
    assert "Only one comparable modality" in consistency["summary"]
