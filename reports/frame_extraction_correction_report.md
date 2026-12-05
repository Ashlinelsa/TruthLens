# TruthLens AI: Frame Extraction Correction

## Scope

The upload frame extraction path was corrected and tested. No model weights, checkpoints, thresholds, dataset splits, or earlier diagnostic reports were changed. No retraining or accuracy evaluation was performed.

## Cause

The previous `extract_upload_frames` implementation read `CAP_PROP_FRAME_COUNT`, calculated five evenly spaced frame ordinals, then called `VideoCapture.set(CAP_PROP_POS_FRAMES, ordinal)` and `read()`. That API requests a seek; it does not ensure the decoder returns the exact requested decoded-frame ordinal for every container and timestamp layout.

The earlier WhatsApp investigation compared the saved JPEGs against a sequential decode. For requested ordinals `[0, 308, 615, 922, 1230]`, the old seek-based images matched ordinals `[0, 308, 580, 823, 1123]`. The source also had irregular presentation timestamps and inconsistent frame-rate metadata. These observations establish that seeking returned different frames for this video. They do not establish the precise internal FFmpeg/OpenCV mechanism responsible for each incorrect seek.

## Changes

`extract_upload_frames` in [`frame_extractor.py`](../preprocessing/frame_extractor.py) now:

1. Opens the video and counts frames by sequentially decoding until `read()` reaches the end. It does not use `CAP_PROP_FRAME_COUNT` to select frames.
2. Applies the existing sampling rule to that decoded count: up to five evenly spaced frame ordinals, including the first and last decoded frame when there is more than one.
3. Reopens the video and sequentially decodes it again, retaining only the selected ordinals. It does not call `CAP_PROP_POS_FRAMES` or seek between frames.
4. Verifies that both passes produce the same number of frames and that every selected frame is non-empty.
5. Keeps the existing 224 × 224 resize and JPEG filenames/output. Detected decode, resize, or write failures raise `FrameExtractionError` rather than silently skipping a frame.

The only application caller is [`app.py`](../application/app.py). It catches extraction errors, displays the reason, and stops analysis instead of continuing with an incomplete frame set. The batch utility [`extract_sample_frames.py`](../preprocessing/extract_sample_frames.py) also calls this shared function and therefore uses the corrected extraction. Separate legacy/dataset extractors such as [`sample_frame_extractor.py`](../preprocessing/sample_frame_extractor.py) were not changed.

The visual model's RGB conversion, 224 × 224 tensor resize, tensor scaling, and ImageNet normalization were not changed. OpenCV still resizes BGR frames and writes JPEGs; the existing inference path opens those JPEGs as RGB. No training-time augmentation was introduced during inference.

## Verification

### Constant-frame-rate video

A generated 11-frame, 10 FPS MJPG video was decoded sequentially. The sampler selected exact ordinals `[0, 2, 5, 8, 10]`, preserving the existing five-frame index policy and covering the first through last decoded frame. Each saved JPEG was readable, 224 × 224, and pixel-identical after JPEG decode to the corresponding resized sequentially decoded source frame. Visual inference processed all five extracted frames successfully in a focused integration test.

### Irregular-timestamp video

A generated VFR Matroska fixture had irregular decoded presentation timestamps:

```text
Decoded ordinals:  0      1     2     3     4     5     6
PTS (seconds):     0.00   0.08  0.20  0.68  0.76  1.56  1.76
```

OpenCV reported `CAP_PROP_FRAME_COUNT = 45`, while sequential decoding produced 7 frames. The corrected extractor counted the decoded frames and selected ordinals `[0, 2, 3, 4, 6]`, with PTS `[0.00, 0.20, 0.68, 0.76, 1.76]` seconds. All saved images matched their selected decoded frames and included both temporal endpoints. This confirms the upload extractor does not depend on the unreliable frame-count property or random-access seeks for this fixture.

### Previously investigated WhatsApp video

Sequential decoding produced 1,231 frames. The corrected extractor selected ordinals `[0, 308, 615, 922, 1230]` at PTS `[0.000000, 8.184256, 17.236456, 24.144622, 29.276678]` seconds. All five saved JPEGs matched the expected decoded frames, and visual inference analyzed all five.

The real V3-B inference smoke test returned a Fake score of **75.13%**, versus the prior seek-based sample's **73.31%**. The different inputs can produce different scores. This was only an inference smoke test; it is not evidence that the extraction correction improves accuracy or changes the video's ground truth.

### Errors and focused suite

Tests verify that a short/inconsistent second decode and a failed JPEG write raise `FrameExtractionError`. The Streamlit caller presents the error rather than proceeding with missing frames.

Focused validation:

- `tests/test_frame_extractor.py`
- `tests/test_visual_pipeline.py`
- `tests/test_visual_training_v3.py`
- Result: **18 passed**
- Pylance syntax checks for the modified application and extraction module: no syntax errors.

## Limitations

- The existing sampling policy spaces frames by decoded ordinal, not by presentation timestamp. It includes the first and last decoded frames, but intervals between samples can be uneven in clock time for VFR media. Switching to PTS-based sampling would be a separate sampling-policy change and was not made.
- OpenCV's `read()` reports failure both at end-of-stream and for some decode errors. The two-pass count check detects inconsistent passes and missing selected frames, but identical premature termination in both passes may not be distinguishable from EOF through this API alone.
- Counting and extracting require two sequential decodes, trading additional processing time for exact ordinal selection without relying on reported frame-count metadata. Only the selected frames are retained in memory.
- The app's separate metadata display still uses OpenCV frame-count/FPS properties; those values may be approximate for VFR files. They no longer control upload frame selection.
- The standalone dataset sampling scripts that independently use `CAP_PROP_POS_FRAMES` were not updated. Their behavior, and whether any existing training frames were affected, has not been evaluated.
- No validation-set comparison, model retraining, threshold change, or accuracy claim was made.
