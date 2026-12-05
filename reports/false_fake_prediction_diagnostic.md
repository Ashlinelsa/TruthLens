# TruthLens AI: False Fake Prediction Diagnostic

**Initial investigation scope:** Read-only inspection of the Streamlit prediction path and saved validation artifacts. No model, dataset, threshold, or prediction files were changed, and no test predictions were evaluated. A later follow-up changed the app's checkpoint selection and diagnostic presentation as recorded below.

## Executive finding

At the time of the initial investigation, the app loaded the V2 visual checkpoint, `visual_model/pretrained_visual_model_stratified_v2.pth`, instead of the later V3-B checkpoint. That configuration has since been corrected as described below.

This mismatch is not, by itself, the full explanation for the known false positives. At the fixed 0.5 validation cutoff, V3-B also incorrectly classified the same six genuine Real validation videos as Fake. The V2 validation artifact likewise has Fake scores above 0.5 for all six. Thus, the evidence points to **visual-model false positives on these videos**, not an inverted class mapping or an inference preprocessing error. The available error analysis finds a resolution-related association, but does not establish that resolution caused the errors.

The app's audio/text handling does not turn an absent modality into Fake evidence. Audio is close to an uninformative 0.5 score for these six examples, while text is excluded from Real/Fake fusion. The initial renderer called the text model's linguistic-risk `fake_probability` a “Fake score”; the follow-up correction changes that label.

## Follow-up correction status

- The app now selects V3-B from the documented `VISUAL_CHECKPOINT_VERSION` setting in `visual_model/visual_inference.py`. The checkpoint was loaded successfully through the production loader; it is ResNet-18 with two outputs, and the saved training config maps Real to 0 and Fake to 1. This change only selects the checkpoint; it does not claim to solve false positives.
- Text output is now labeled “Linguistic Risk Score,” with an explicit note that it does not establish video authenticity or manipulation.
- The app's Prediction diagnostics expander reports the active checkpoint filename, analyzed-frame count and per-frame Fake scores, mean visual score, audio/text availability and scores, modalities used, normalized effective fusion weights, final score, threshold, and assessment. It displays the checkpoint filename only, not its absolute filesystem path.
- Fusion score calculation and thresholds were not changed. The engine now exposes its existing decision threshold and normalized effective weights for diagnostics.

## Exact prediction pipeline

1. [`application/app.py`](../application/app.py) saves the upload, inspects metadata, and calls `extract_upload_frames`.
2. [`preprocessing/frame_extractor.py`](../preprocessing/frame_extractor.py) selects up to five evenly spaced frames using indices from the first through last video frame, resizes each to 224 × 224, and writes JPEGs.
3. [`visual_model/visual_inference.py`](../visual_model/visual_inference.py) opens each JPEG with PIL, converts it to RGB, resizes to 224 × 224, converts to a tensor, and applies ImageNet normalization. It batches the tensors and runs the loaded ResNet-18 with softmax.
4. It averages each frame's two-class probabilities across the analyzed frames. The visual label is `argmax` of those averages; class index 0 is Real, index 1 is Fake. It returns mean class scores, per-frame Fake scores, frame count, and checkpoint name/version.
5. If an audio stream is detected, [`audio_model/audio_inference.py`](../audio_model/audio_inference.py) extracts at most the first five seconds as mono 16 kHz audio, makes a 128 × 128 normalized Mel spectrogram, and runs the audio CNN. Its class indices are Real 0 and Fake 1.
6. [`text_model/text_inference.py`](../text_model/text_inference.py) transcribes up to 30 seconds with Whisper and scores the transcript with the text classifier. Its class 1 means potentially misleading linguistic patterns—not a visually manipulated video.
7. The app calls [`multimodal_fusion/fusion_engine.py`](../multimodal_fusion/fusion_engine.py) with visual and audio results and explicitly passes `None` for text. It derives each Fake score from the prediction and confidence, weights the available modalities, and labels a fused score of at least 0.5 “Suspicious.”

## Checkpoint and class mapping

- **Visual checkpoint configured after correction:** `visual_model/pretrained_visual_model_stratified_v3_b.pth`.
- `visual_model/visual_inference.py` has one `VISUAL_CHECKPOINT_VERSION` setting that selects the checkpoint filename. V3-B is saved separately by [`visual_model/v3_training.py`](../visual_model/v3_training.py).
- **Audio model loaded:** `audio_model/best_audio_model.pth` (raw state dict).
- **Text model loaded:** `text_model/truthlens_text_combined_model.joblib`.
- The V2 loader validates the checkpoint architecture, two-class count, and exact class-name order `["Real", "Fake"]` before loading state. The V3-B training config also records `real: 0`, `fake: 1`. No evidence of an inverted visual class mapping was found.
- Audio training labels and inference use Real 0 / Fake 1. The text inference code finds indices from the model's `classes_` rather than assuming order and uses class 1 as the linguistic-risk score.

## Thresholds and video aggregation

- **App visual decision:** `argmax` of mean visual probabilities. For two classes this is Fake when the averaged Fake score is **greater than 0.5**; an exact tie resolves to Real because Real is class index 0.
- **Audio decision:** `argmax` of the two softmax probabilities; Fake when Fake probability is greater than 0.5, with a tie resolving to Real.
- **Text decision:** `fake_probability >= 0.5`; here “Fake” means a potentially misleading transcript pattern, not a deepfake video.
- **V3-B validation decision:** Fake when the five-frame mean Fake probability is **at least 0.5**. Threshold tuning was explicitly disabled in the V3-B config.
- **App fusion decision:** Suspicious when the fused score is **at least 0.5**. This is an experimental score, not a calibrated probability.
- A separate V2 test-evaluation script specifies `VIDEO_THRESHOLD = 0.40`, selected on validation data. The app does not load or use that setting; its visual inference uses `argmax` instead. Do not treat the evaluation-script threshold as the deployed threshold.
- Frame probabilities are averaged arithmetically per video. The V3 training validator also averages per-frame Fake probabilities. The upload sampling and training sampling both use evenly spaced indices; uploads can have fewer than five usable frames if the video is shorter or reads fail.

## Preprocessing comparison

| Operation | V3-B evaluation/training validation | Uploaded video inference | Finding |
|---|---|---|---|
| RGB | PIL `convert("RGB")` | PIL `convert("RGB")` after JPEG extraction | Match |
| Resize | 224 × 224 | OpenCV extraction to 224 × 224, then transform resize to 224 × 224 | Match |
| Tensor | `ToTensor()` (HWC uint8 to CHW float in [0, 1]) | Same transform | Match |
| Normalize | ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` | Same transform | Match |
| Frames/video | Five evenly spaced dataset frames | Up to five evenly spaced upload frames | Same intended sampling; fewer possible on short/failed reads |

Training augmentation (horizontal flip and mild brightness/contrast jitter) is training-only; validation and inference both omit it. No RGB, resize, tensor, or normalization mismatch was found.

## Scores for the six known Real false positives

The rows below join saved V2 visual validation scores, audio and text validation scores, and the six V3-B false-positive IDs. The **historical V2-era fusion score** is recomputed from the V2 visual and audio Fake scores using the app's effective available-modality weights: 0.40 visual and 0.35 audio, normalized by 0.75. Text is shown for interpretation but is **not included** in fusion. These are validation-artifact calculations, not predictions from the corrected V3-B app configuration.

| Real validation video | V2 visual Fake | Audio Fake | Text “misleading” | Historical V2-era fusion Fake | Assessment |
|---|---:|---:|---:|---:|---|
| `arabic_real_Real_22` | 0.595090 | 0.500466 | 0.549027 | 0.550932 | Suspicious |
| `arabic_real_Real_2719` | 0.596434 | 0.501532 | 0.667565 | 0.552147 | Suspicious |
| `english_real_Real_1289` | 0.767953 | 0.500646 | 0.456184 | 0.643210 | Suspicious |
| `hindi_real_Real_1912` | 0.578659 | 0.497679 | 0.378530 | 0.540868 | Suspicious |
| `hindi_real_Real_857` | 0.644514 | 0.500250 | 0.540905 | 0.577191 | Suspicious |
| `hindi_real_Real_95` | 0.573653 | 0.499986 | 0.570598 | 0.539275 | Suspicious |

The V3-B per-video error artifact reports these same six as false positives, with V3-B visual Fake scores respectively 0.651281, 0.843985, 0.780534, 0.680366, 0.729852, and 0.743905. These are V3-B scores, not the app's current V2 outputs. In all six joined audio rows, the Fake score is between 0.497679 and 0.501532—effectively near 0.5—and contributes little meaningful separation. Text scores vary and are not part of fusion.

### V3-B validation result

The saved V3-B validation metrics report 30 videos (15 Real, 15 Fake), accuracy 63.33%, precision 62.50%, recall 66.67%, F1 64.52%, and confusion matrix `[[9, 6], [5, 10]]`. This is six false positives among 15 Real videos (40%). These are validation findings only.

## Fusion and missing modalities

- Configured fusion weights are visual 0.40, audio 0.35, text 0.25. In the app text is deliberately excluded, so when visual and audio are both available their effective normalized weights are 53.33% visual and 46.67% audio.
- `None` results or results without confidence are skipped and the remaining weights are renormalized. An absent audio stream is passed as no audio result; missing audio/text does **not** create Fake evidence. A visual-only assessment remains possible, and the UI explicitly notes the unavailable modalities are excluded.
- The six validation audio scores are nearly 0.5, so the fusion result is principally tracking the visual score. The fused suspicious assessments do not independently confirm manipulation.
- The text classifier's score represents linguistic risk. The app correctly excludes it from fusion. The original generic renderer's “Fake score” label for text was corrected to “Linguistic Risk Score”; this display issue did not cause the visual model's false positives.

## Bugs and model limitations

### Verified issues

1. **Runtime checkpoint is not the V3-B checkpoint.** The original app's fixed V2 path did not match the later V3-B checkpoint and validation artifact. This selection discrepancy is corrected; it was not sufficient to explain the six known false positives because both V2 and V3-B validation artifacts contain them.
2. **Text score display label was semantically misleading.** The text result could be displayed as a “Fake score.” The app now labels it as a linguistic-risk score and keeps it out of manipulation fusion.
3. **V2 evaluation threshold is not the app threshold.** The V2 evaluation script's 0.40 cutoff is not used by app inference, which uses a 0.5 argmax decision. This means those evaluation settings do not describe the app's deployed decision rule.

### No evidence found for

- Inverted Real/Fake mapping in the visual checkpoint loader or inference.
- Upload/train mismatch in RGB conversion, 224 × 224 resize, tensor conversion, or ImageNet normalization.
- Incorrect per-frame to video averaging.
- Missing modalities being treated as Fake evidence.
- Text score being included in the app's Real/Fake fusion.

### Likely model limitations

- V3-B and V2 make high-Fake-score errors on the same six Real validation videos, indicating these examples are not marginal cutoff/tie cases.
- Existing validation error analysis reports lower mean source resolution for false-positive Real videos than correctly classified Real videos (1.34 MP vs 2.19 MP), alongside a training-set Real/Fake resolution imbalance. This is a plausible shortcut/generalization concern, not proof of causation. The model receives resized frames, but resizing cannot restore missing source detail.
- V3-B's validation set is small (30 videos), and its false-positive rate on Real is high. The observed performance is not sufficient to claim robust generalization.
- The audio classifier's scores around 0.5 on these cases provide little useful corrective signal. Text measures transcript language rather than visual authenticity and should remain a separate signal.

## Recommended corrective actions

1. **Completed:** select and document the intended visual checkpoint. The app now uses the validated V3-B file, whose load was verified; do not assume the switch fixes these false positives.
2. Keep the existing threshold unchanged until a properly sized, representative validation study supports a change. Record the deployed threshold alongside the model version and ensure evaluation and app inference use the same rule.
3. Investigate resolution and other correlated dataset properties with a balanced or matched-resolution validation design; measure effects rather than assuming resolution caused the errors. Keep split boundaries intact and do not tune against test predictions.
4. **Completed:** expose per-frame visual probabilities and model version in diagnostics, and label transcript classification as linguistic risk.
5. Treat audio as a separate corroborating modality until its validation performance demonstrates meaningful discrimination; its current near-0.5 scores should not be read as strong evidence either way.

## Evidence files

- Runtime flow and fusion inputs: [`application/app.py`](../application/app.py)
- Visual inference and transform: [`visual_model/visual_inference.py`](../visual_model/visual_inference.py)
- Checkpoint validation: [`visual_model/model_utils.py`](../visual_model/model_utils.py)
- V3-B training/config/validation aggregation: [`visual_model/v3_training.py`](../visual_model/v3_training.py), [`reports/pretrained_visual_training_config_v3_b.json`](pretrained_visual_training_config_v3_b.json), [`reports/pretrained_visual_validation_metrics_v3_b.json`](pretrained_visual_validation_metrics_v3_b.json)
- V3-B per-video errors and resolution analysis: [`reports/v3_validation_per_video_error_analysis.csv`](v3_validation_per_video_error_analysis.csv), [`reports/v3_validation_error_analysis.md`](v3_validation_error_analysis.md)
- V2 visual validation scores: [`reports/visual_validation_predictions_stratified_v2.csv`](visual_validation_predictions_stratified_v2.csv)
- Audio/text validation scores: [`reports/audio_validation_predictions.csv`](audio_validation_predictions.csv), [`reports/text_validation_predictions.csv`](text_validation_predictions.csv)
- Fusion behavior: [`multimodal_fusion/fusion_engine.py`](../multimodal_fusion/fusion_engine.py)
- Dataset/upload frame extraction: [`preprocessing/sample_frame_extractor.py`](../preprocessing/sample_frame_extractor.py), [`preprocessing/frame_extractor.py`](../preprocessing/frame_extractor.py)
