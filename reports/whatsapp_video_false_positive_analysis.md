# WhatsApp Video False-Positive Diagnostic

## Scope and conclusion

This is a diagnostic of the uploaded file `WhatsApp Video 2026-12-05 at 6.06.50 PM.mp4` using the current application pipeline. The uploaded file and its five existing app-extracted JPEGs were read only. No weights, thresholds, splits, application code, or predictions were changed. The new report was created only after confirming that its target filename did not already exist.

The reported visual and audio scores reproduce with the current V3-B visual checkpoint and audio checkpoint. The result is not caused by reversed Real/Fake labels or a mismatch in RGB conversion, tensor scaling, or ImageNet normalization. A concrete sampling issue was found: the app asks OpenCV for frame indices `[0, 308, 615, 922, 1230]`, but for this video the saved images match sequentially decoded frames `[0, 308, 580, 823, 1123]`. The source has nonuniform presentation timestamps and inconsistent frame-rate metadata. This makes the selected temporal samples differ from the requested indices; it is a plausible contributor, not proof of why the classifier gives high Fake scores.

The overall fusion result is **Suspicious** at 62.84%, but the engine labels its indication **Uncertain indication**. The visual branch's 73.31% is a softmax score, not a calibrated probability that the video is manipulated. This analysis does not determine whether the video is authentic or manipulated.

## Source and extraction details

OpenCV reports 1,231 frames at 42.0352 FPS and dimensions 1248 × 576. The app calculates duration as `frame_count / fps`, giving 29.285 seconds (displayed as 29.29). FFmpeg reports an MP4 duration of 29.50 seconds; its stream metadata reports H.264 High, yuv420p, 1248 × 576, 42.04 FPS, 120 tbr, and a 1/90,000 time base. The video stream reports about 894 kb/s; the AAC audio stream is 44.1 kHz stereo at about 127 kb/s.

The upload extractor in [`frame_extractor.py`](../preprocessing/frame_extractor.py):

1. Reads `CAP_PROP_FRAME_COUNT` (1,231) and chooses five frames.
2. Calculates `round(i * (total_frames - 1) / 4)` for `i = 0..4`, requesting indices **0, 308, 615, 922, 1230**.
3. For each index, calls `cap.set(CAP_PROP_POS_FRAMES, index)`, reads one frame, resizes it to 224 × 224, and saves `upload_frame_01.jpg` through `upload_frame_05.jpg`.

The app's existing five JPEGs were byte-identical to a fresh run of that extractor. Separately, byte-matching each saved JPEG to a sequential OpenCV decode identified the actual decoded frame ordinals below. FFmpeg `showinfo` PTS for those matched frames confirms the presentation timestamps. Thus the timestamps below describe the **actual saved frames**, not just `requested_index / reported_fps`.

| App JPEG | Requested index | Matched decoded ordinal | Actual presentation timestamp | Visual Fake score |
|---|---:|---:|---:|---:|
| `upload_frame_01.jpg` | 0 | 0 | 0.000000 s | 52.2360% |
| `upload_frame_02.jpg` | 308 | 308 | 8.184256 s | 66.9596% |
| `upload_frame_03.jpg` | 615 | 580 | 15.833300 s | 78.8582% |
| `upload_frame_04.jpg` | 922 | 823 | 22.922922 s | 84.3650% |
| `upload_frame_05.jpg` | 1230 | 1123 | 28.251056 s | 84.1335% |

These are not evenly spaced timestamps: the gaps are approximately 8.184, 7.649, 7.090, and 5.328 seconds. This is consistent with the video's nonuniform timing and OpenCV's frame-index seeking behavior. `CAP_PROP_POS_MSEC` after the app-style seek/read agrees with the listed PTS, while the actual decoded ordinals show that three seeks did not return the requested ordinal. The app does not currently record timestamps or verify which decoded frame a seek returned.

The dataset's [`sample_frame_extractor.py`](../preprocessing/sample_frame_extractor.py) also selects evenly spaced indices using `CAP_PROP_POS_FRAMES`. It has the same potential behavior on videos with irregular timestamps. No PTS audit of the full training dataset was performed, so the extent of this issue in training data is unknown.

## Visual prediction and preprocessing

The active checkpoint is **`pretrained_visual_model_stratified_v3_b.pth`**, version `v3_b`. It was loaded through [`model_utils.py`](../visual_model/model_utils.py); the checkpoint loader validates the ResNet-18 architecture, two output classes, and class ordering `Real = 0`, `Fake = 1`. V3-B training config uses the same class mapping.

[`visual_inference.py`](../visual_model/visual_inference.py) applies PIL RGB conversion, resize to 224 × 224, `ToTensor()` (float channel-first data scaled to [0, 1]), and ImageNet normalization with means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`.

The training/evaluation path also reads the extracted JPEG as RGB and applies 224 × 224 resize, `ToTensor()`, and the same ImageNet normalization. For each of the five uploaded frames, the inference tensor was exactly equal to the V3-B evaluation transform tensor. The saved frame JPEGs also exactly matched fresh app extraction. **No train/inference RGB, resize, tensor, or normalization mismatch was found.**

The video-level Fake score is the arithmetic mean of the five per-frame softmax Fake scores:

```text
(0.52236021 + 0.66959566 + 0.78858155 + 0.84364951 + 0.84133482) / 5
= 0.73310435 = 73.3104%
```

The prediction is Fake because this mean exceeds the visual model's implicit 0.5 argmax boundary. The first two scores average about 59.60%; the last three average about 82.45%. This pattern is observed in this five-frame sample; it does not establish a causal scene effect.

## Content and image-quality observations

The five sampled square frames visibly contain large sequence-number overlays (`#1`, `#1`, `#3`, `#4`, `#5`) and a small corner mark/watermark-like graphic. The content also changes substantially across samples: the first two show a water/watercraft scene, followed by a close-up animal, a person, and a coastal scene. The later three frames have higher Fake scores. These observations make overlays and scene changes reasonable hypotheses for controlled testing, but do not prove that either caused the predictions.

The source is 1248 × 576 (aspect ratio about 2.17:1); the app stretches each frame to a square 224 × 224 image. This can distort scene geometry and discard detail. Training-frame extraction also resizes to a square, so the operation is not an inference-only mismatch, but it may still be a model limitation for wide video. The source is H.264/yuv420p and reports an approximately 894 kb/s video bitrate. These values establish lossy compression, not that compression artifacts caused the Fake score; no codec-quality or artifact-causality test was run.

## Audio and text

The source contains an AAC 44.1 kHz stereo stream. [`audio_inference.py`](../audio_model/audio_inference.py) extracts only the first five seconds, converts to mono 16 kHz PCM, and uses Librosa to generate a 128-bin Mel spectrogram (`n_fft=1024`, `hop_length=256`). It converts power to dB relative to the maximum, clips to [-80, 0] dB, maps to [0, 1], and resizes to 128 × 128 before the CNN.

Running the current audio inference produced:

- Real: **49.1314%**
- Fake: **50.8686%**
- Softmax log-odds (Fake vs Real): **0.03475**

The class scores are nearly tied; the Fake argmax is only 0.87 percentage points above 50%. The output demonstrates a weak model preference, not strong audio evidence. The score alone cannot identify which acoustic features produced the small logit difference.

The supplied application result reports **Insufficient Speech**. In the corresponding empty-transcript path, `predict_text` has no Fake score; the app excludes text from manipulation fusion (passes `None` for text), so it contributes no Fake evidence.

## Fusion and uncertainty presentation

The fusion engine uses configured weights Visual = 0.40, Audio = 0.35, Text = 0.25. With text unavailable and excluded, the available weights are renormalized:

- Visual effective weight: 0.40 / 0.75 = **53.3333%**
- Audio effective weight: 0.35 / 0.75 = **46.6667%**

Using the unrounded observed scores:

```text
(0.40 × 0.7331043482 + 0.35 × 0.5086860061) / (0.40 + 0.35)
= 0.6283758
```

The engine rounds this to **62.84%**. The fusion decision threshold is **50%**, so the assessment is **Suspicious**. Its “Stronger indication” band begins at 65%; 62.84% therefore receives **Uncertain indication**. The app also labels the score experimental and not calibrated.

The app does display the visual branch as “Fake” with “Model confidence 73.31%,” where confidence is the maximum softmax score. That value is not calibrated by the evidence inspected here. Therefore:

- The **final fused result is not presented as a confident Fake classification**: it is “Suspicious” with an “Uncertain indication.”
- The branch-level “Model confidence” wording can appear stronger than warranted because softmax confidence is not shown to be calibrated. The branch prediction itself is the current argmax result, not a claim about ground truth.

No threshold change is recommended from this single video.

## Supported findings, limits, and next experiments

**Supported by this run**

- Current V3-B visual and audio inference reproduce the reported visual score (73.3104%) and audio score (50.8686%).
- The five app JPEGs, their actual decoded ordinals, their PTS timestamps, and their individual visual scores are recorded above.
- The app's inference preprocessing matches V3-B evaluation preprocessing exactly for the five extracted frames.
- Three `CAP_PROP_POS_FRAMES` seeks returned frames whose sequential decode ordinals differ from the requested frame indices.
- Visible overlays, a corner mark, scene changes, square stretching, and compressed H.264 input are present; none is proven to cause the classification.
- Text is unavailable and is excluded from fusion. Fusion arithmetic, normalized weights, threshold, and uncertainty band reproduce the displayed result.

**Limitations**

- “Genuine-looking” is not ground-truth verification. This report does not determine authenticity or manipulation.
- The five sampled frames are sparse; transient content between them is not evaluated.
- The audio classifier's scores do not reveal which sound features drove its output; the audio model is not calibrated here.
- The extraction tests cover normal frame-index behavior but do not validate VFR seeking. The observed seek mismatch has not been audited across training videos.
- Visual overlay/scene observations are qualitative. No controlled ablation, saliency analysis, or broad validation study was run.

**Recommended experiments**

1. Add a validation-only VFR sampling check that decodes sequentially or selects by presentation timestamp, then records actual frame PTS alongside each saved frame. Compare requested and decoded indices before changing the extractor.
2. On held-out validation examples, compare per-frame/video outputs from current index-seek sampling versus PTS-aware sampling. Keep the current checkpoint and threshold fixed for this experiment.
3. Evaluate overlays, watermarks, scene changes, and aspect-preserving versus square resize as separate controlled analyses across multiple validation videos; do not infer causation from this clip alone.
4. Report visual softmax as a raw model score unless calibration is established, and retain the fused “Uncertain indication” for this observed score.

## Validation performed

- Current V3-B model load and inference on the actual upload: completed; scores reproduced.
- Fresh app-style extraction: five frames; all five JPEGs matched the app's saved JPEGs byte-for-byte.
- Inference versus V3-B evaluation transform: exact tensor equality on all five frames.
- Focused tests: `tests/test_visual_pipeline.py` and `tests/test_visual_training_v3.py` — **14 passed**.
- No application, model, weight, dataset, split, threshold, or prediction file was modified.
