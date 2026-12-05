# Modality Consistency and Explainability Review

## Scope and observed result

This update changes consistency labels and human-readable explanations only. It does not rerun inference or create new predictions. The observed outputs below are the values supplied for this review:

- Visual Fake score: **73.82%**
- Audio Fake score: **50.87%**
- Linguistic Risk Score: **49.45%**
- Text result: **No Misleading Pattern Detected**
- Fusion score: **63.11%**
- Assessment: **Suspicious**
- Indication: **Uncertain indication**
- Fusion modalities: **visual, audio**

## Findings in the previous reporting

- The consistency check reported only whether categorical outputs disagreed. When visual and audio labels matched, the app displayed “No disagreement,” without indicating that one output could be nearly neutral.
- The app passed `None` for text to fusion, correctly keeping linguistic risk out of the visual/audio score, but did not pass the available text result to consistency reporting to explain that distinction.
- The standalone explanation utility included text in fusion and compared its linguistic-risk class as if it were a visual/audio manipulation class.
- Explanations described branch outputs as manipulation indicators and used “all modality assessments agree,” which could overstate what a near-neutral score or a non-comparable text result supports.
- The displayed fusion score did not show its normalized weighted-mean calculation.

## Changes made

### Consistency categories

`detect_inconsistencies` now compares only visual and audio Real/Fake categories and reports:

- **Categorical agreement** when both comparable branch labels match.
- **Strong agreement** only when both labels match and both Fake scores fall outside a reporting-only near-neutral band.
- **Weak/near-neutral agreement** when labels match but at least one score is near neutral.
- **Categorical disagreement** when visual and audio labels differ.
- **Not assessable** when fewer than two comparable branches are available.
- **Skipped and non-comparable modalities** separately, including why an available text result is not compared with manipulation labels.

The near-neutral reporting band is **45%–55% Fake score**, inclusive. This is a new explainability descriptor only: it does not change model predictions, fusion inputs, fusion weights, the 50% assessment threshold, or the existing indication bands. It is not a calibration claim.

For the supplied visual/audio values, the categorical outputs are on the Fake side, but the Audio Fake score of **50.87%** is inside the near-neutral band. The correct summary is categorical agreement with weak/near-neutral audio output—not strong agreement or strong audio evidence.

Text is handled as an independent linguistic-risk signal. The reported **49.45% Linguistic Risk Score** and “No Misleading Pattern Detected” result remain displayable, but are not interpreted as a deepfake probability or compared against visual/audio manipulation labels.

### Fusion calculation and explanation

The fusion arithmetic and configured weights remain unchanged. The engine now exposes calculation components so the app and explanation utility can describe the existing score calculation:

1. Convert each included branch output to a Fake score (`confidence` for a Fake argmax, otherwise `1 - confidence`).
2. Multiply each available Fake score by its configured weight.
3. Divide the weighted sum by the sum of included weights. Equivalently, normalize the included weights and take their weighted mean.

For the supplied result, text is excluded and the configured visual/audio weights are 0.40 and 0.35. The effective weights are 53.33% and 46.67%. Using the displayed, rounded branch scores:

```text
(0.40 × 0.7382 + 0.35 × 0.5087) / (0.40 + 0.35)
= 0.6311, or 63.11%
```

This matches the supplied fusion score to displayed precision. It remains an **experimental weighted assessment score**, not a calibrated probability. The assessment threshold (50%) and “Stronger indication” bands (at or beyond 65%/35%) were not changed.

The Streamlit consistency section now reports categorical status and agreement strength separately. Its explainability summary identifies near-neutral audio output, presents text separately, and shows the calculation terms, assessment, indication, and threshold. The standalone explanation engine and report utility now follow the same text-exclusion semantics.

## Focused tests

Added `tests/test_modality_consistency.py` to cover:

- The supplied 73.82% visual / 50.87% audio values: weak categorical agreement, near-neutral audio, fusion score unchanged, and text excluded/non-comparable.
- Strong categorical agreement when both branch scores are outside the reporting band.
- Categorical disagreement with opposing branch labels.
- Missing audio and a separately available, non-comparable text result.
- Explanation language for raw Fake scores, linguistic risk, near-neutral audio, and the normalized weighted mean.

Validation command:

```text
python -m pytest tests -q
22 passed
```

No model inference was run as part of this update. No model weights, training configuration, dataset split, prediction threshold, fusion weight, or prediction was changed.

## Files changed

- `multimodal_fusion/fusion_engine.py`
- `application/app.py`
- `explainable_ai/explanation_engine.py`
- `explainable_ai/explanation_report.py`
- `tests/test_modality_consistency.py`
- `reports/modality_consistency_improvement_report.md`
