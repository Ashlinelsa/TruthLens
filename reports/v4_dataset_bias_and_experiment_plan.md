# V4 dataset bias and experiment-design audit

## Scope and guardrails

This is a read-only dataset and experiment-design audit. No model was trained, no checkpoint or threshold was changed, and no model test evaluation was run.

The local `datasets/deepfake-video-9.6k` tree contains 400 source videos (200 in each class), not 9,600. A recursive inventory found 400 video-container files in the datasets tree; the separate FaceForensics++ directory contains extracted image assets but no additional video containers. The source-metadata audit below covers all 400 local videos. This necessarily includes metadata for videos assigned to the held-out test split, but uses no test predictions, test model metrics, or test-based model decisions.

## Measured evidence

### Dataset inventory and split

| Inventory | Real | Fake | Total |
|---|---:|---:|---:|
| Local source videos | 200 | 200 | 400 |
| Current stratified manifest | 100 | 100 | 200 |
| Current train split | 70 | 70 | 140 |
| Current validation split | 15 | 15 | 30 |
| Current test split | 15 | 15 | 30 |
| Source videos not in the current manifest | 100 | 100 | 200 |

`dataset_split_original.csv` and `dataset_split_stratified.csv` contain the same 200 video IDs. The stratification script splits that 200-row input into 140/30/30 and stratifies on the combined filename language prefix and class label. It does not choose the 200-row subset from the full local inventory. The method that selected that subset is not recorded in the inspected artifacts.

The split is video-level: each manifest row names one video and one frame folder, and the split script asserts that video IDs are disjoint. The manifest has no person, source-video, recording-session, or other source-group field, so it does not establish identity-level separation.

| Filename language prefix | Full inventory Real/Fake | Current 200 Real/Fake | Outside manifest Real/Fake |
|---|---:|---:|---:|
| Arabic | 53 / 54 | 26 / 27 | 27 / 27 |
| English | 58 / 57 | 31 / 30 | 27 / 27 |
| German | 42 / 44 | 21 / 22 | 21 / 22 |
| Hindi | 47 / 45 | 22 / 21 | 25 / 24 |

Class and language counts are close in the selected and unselected halves. Language names are inferred from filename prefixes; no language or source provenance metadata beyond these labels was found.

### Original-video metadata across all 400 local videos

The table gives mean and median. Dimensions and file sizes come from the existing per-video metadata artifacts; aspect ratio is width divided by height. Estimated total bitrate is file size divided by duration and includes audio/container overhead. Video-stream bitrate is the reported video-stream field read from the container headers using PyAV; it is not an independently measured encode-quality metric.

| Property | Real mean / median | Fake mean / median |
|---|---:|---:|
| Width (px) | 1504 / 1920 | 1150 / 972 |
| Height (px) | 1120 / 1080 | 888 / 1080 |
| Resolution (MP) | 1.769 / 2.074 | 1.159 / 0.922 |
| Aspect ratio | 1.349 / 1.483 | 1.261 / 1.000 |
| File size (MB) | 2.90 / 2.01 | 4.43 / 2.43 |
| Duration (s) | 13.56 / 10.00 | 21.66 / 12.00 |
| FPS | 26.41 / 25.00 | 26.30 / 25.00 |
| Estimated total bitrate (kbps) | 1862 / 1583 | 1864 / 1414 |
| Container-reported video-stream bitrate (kbps) | 1725 / 1447 | 1738 / 1276 |

Notable measurements:

- 63/200 Fake videos are exactly 512x512; none of the 200 Real videos are 512x512. Conversely, 93 Real and 63 Fake videos are 1920x1080. The classes therefore have both a substantial resolution association and substantial resolution overlap.
- Median height and FPS are the same in both classes. Resolution and aspect-ratio distributions are not identical.
- Fake videos are longer and larger on average, while estimated total bitrate means are nearly equal. File size and duration are correlated within each class (Pearson correlation about 0.67 for Real and 0.63 for Fake); file size alone should not be read as compression quality.
- Container-header inspection found H.264 in 399/400 videos and HEVC in one Fake video. AAC audio was present in all 400. Thus codec labels are mostly shared, though the single HEVC file is a class-specific exception.
- Resolution differences remain within three of the four language-prefix groups: mean resolution in MP is Arabic Real/Fake 1.157/0.704, English 1.796/1.757, German 2.074/1.000, and Hindi 2.154/1.104. This weakens a language-mixture-only explanation but does not identify the cause of the differences.

### Does the current 200-video subset resemble the full local inventory?

The following compares each class in the current 200-row manifest with the 100 videos of that class outside it. All measurements are source metadata, not model scores.

| Class and group | Mean resolution (MP) | Mean aspect ratio | Mean file size (MB) | Mean duration (s) | Mean FPS |
|---|---:|---:|---:|---:|---:|
| Real, current manifest | 1.765 | 1.398 | 3.128 | 14.594 | 26.630 |
| Real, outside manifest | 1.773 | 1.300 | 2.671 | 12.523 | 26.191 |
| Fake, current manifest | 1.095 | 1.251 | 4.368 | 22.709 | 26.405 |
| Fake, outside manifest | 1.223 | 1.271 | 4.483 | 20.619 | 26.196 |

The split has similar broad metadata and language/class balance to the remaining local videos, although there are measurable differences in resolution, aspect ratio, file size, and duration. Because the method for choosing the 200-row subset is undocumented, these similarities do not prove random or representative sampling. The current 200 videos cannot be certified as representative of a 9.6k population that is not present locally.

Only 100 source videos per class currently have extracted-frame folders (five frames each) in `extracted_frames`; the other 100 per class have source videos and metadata but no extracted frames in that directory.

### Existing visual evidence and V3 validation errors

- The existing simple visual-bias experiment uses 140 training videos (70/class), up to three frames per video, and video-level five-fold stratified cross-validation. A logistic regression on brightness, contrast, sharpness, and color features reports mean accuracy 0.564 and F1 0.547. These results show weak label-associated signal in basic image statistics; they do not prove that ResNet18 uses the same features. The folds are video-level, but source/person grouping is unavailable.
- V3-A and V3-B each misclassified the same six of 15 Real validation videos as Fake (40% Real false-positive rate at the fixed 0.5 threshold). V3-A also had seven Fake false negatives; V3-B had five.
- In the V3 validation error groups, Real false positives had lower mean source resolution than correctly classified Real videos (1.343 vs 2.192 MP) and higher mean brightness (133.6 vs 89.4). Fake false negatives had higher mean resolution than correctly classified Fake videos (V3-A 2.019 vs 0.344 MP; V3-B 1.710 vs 0.833 MP). These are descriptive associations from only 30 validation videos.
- The V3-B training history shows frame-level training accuracy rising from 0.693 to 0.996 by epoch 5 while video-level validation loss rises from 0.635 at epoch 1 to 1.114 at epoch 5. V3-A training accuracy also rises while its validation loss is best at epoch 1 and worsens thereafter. This is evidence of training/validation divergence, especially for V3-B, not a diagnosis of a single cause.

## Possible explanations, not proven causes

1. **Resolution or resampling shortcut.** The full-inventory resolution disparity, Fake-only 512x512 group, within-language differences, and validation-error pattern make resolution-related cues a credible risk. Although all frames are resized to 224x224 for V3, resize interpolation, upscaling, detail loss, and compression artifacts can remain visible. No saliency or causal intervention established that the model uses these cues.
2. **Duration and source-quality confounding.** File size tracks duration, but the model receives sampled frames rather than the container's file size or bitrate. Duration can nevertheless change which content is sampled. The available bitrate fields are not direct quality measurements, and no codec/bitrate disparity is apparent beyond one HEVC file.
3. **Source identity and recording conditions.** Filenames encode a language prefix, class token, and numeric suffix, but the artifacts contain no actor/person, original-source URL, camera, recording-session, or generation-pair identifiers. A matching numeric suffix exists for `german_real_Real_695` and `german_fake_Fake_695`; the Real file is in current train and the Fake file is outside the manifest. This is only a possible pair based on naming, not evidence of shared identity. Other identity or source overlap cannot be ruled out from the available metadata.
4. **Language or content association.** Language counts are fairly balanced, and the resolution gap persists within three language prefixes. Scene content, faces, lighting, and collection source may still be confounded with class; the available reports do not establish this.
5. **Overfitting on a small training set.** V3-B's near-perfect training-frame accuracy alongside worsening validation loss is consistent with overfitting. Additional independent videos may help, but adding data or augmentation does not guarantee improved generalization.

The available evidence supports treating resolution and visual quality as hypotheses to test. It does not establish that either is the root cause of V3 errors or that any individual video is authentic or manipulated.

## Proposed controlled V4 experiment

Do not begin training until the experiment and data manifest are approved. Keep the existing split CSV and all V2/V3 artifacts unchanged.

### Data and separation plan

1. Keep all existing 140 train, 30 validation, and 30 test video IDs assigned to their current splits. Do not move frames or videos across them.
2. Before adding data, run exact and perceptual duplicate checks across all 400 sources and extracted frames. Seek source/person/session IDs from dataset provenance if possible. Group known related originals/manipulations and duplicate/near-duplicate videos so a group cannot cross train, validation, and test.
3. If source-group metadata is unavailable, state that video-level separation is the strongest verified guarantee. Do not add a candidate video to train if evidence links it to a locked validation/test video; quarantine it pending review.
4. The 200 currently unmanifested videos (100/class) are a balanced expansion candidate. After the checks above, extract the same five deterministic frames per safe candidate and add those videos to **training only** in a new, immutable `dataset_split_v4.csv`. If all 200 pass, V4 would have 340 train videos (170/class) and retain the same 30 validation and 30 test videos. Report excluded or unresolved groups rather than silently dropping them.
5. Split by video/source group before frame extraction or augmentation. All five frames, augmented views, and derived crops from one video stay within that video's split. Fit class weights, metadata scalers, resolution bins, and any sampling policy on training rows only.

### Arms to isolate the suspected cues

Use the V3-B ResNet18 setup as the fixed model baseline (train layer4 and classifier), same optimizer/LRs, five frames per video, video-level probability aggregation, seed set, and training budget across arms. Keep ordinary flip/brightness/contrast augmentation identical where applicable.

| Arm | Training data and intervention | Purpose |
|---|---|---|
| V4-1 full-data baseline | All safe V4 train videos; existing V3-B preprocessing and augmentation | Measure the effect of adding independent training videos without changing the model recipe |
| V4-2 common-resolution-support control | Only training videos in predeclared resolution bins represented by both classes; standard V3-B augmentation | Control for the data reduction required to compare resolution-balanced training |
| V4-3 resolution-balanced | The exact same videos as V4-2, with a training-only sampler or per-video weights that balance class proportions within those resolution bins | Test whether reducing class-resolution association changes validation behavior |
| V4-4 quality-robust augmentation | Same full training set as V4-1, with label-independent random downsample/upscale and mild re-encoding/JPEG-quality variation applied to training frames only | Test robustness to image-quality variation without using class-specific transforms |

The Fake-only 512x512 stratum has no exact Real counterpart. V4-2/3 must explicitly report the common-support videos retained and the unsupported stratum omitted; do not imply that this matched arm represents the full dataset. Keep the full-data baseline and quality-augmentation arm to measure performance on the complete safe train pool.

Use at least three predeclared random seeds if compute permits, and report each run plus aggregate variability. Keep model architecture, optimizer, epochs/early stopping, frame sampling, and seed paired across comparisons. Do not choose arms or hyperparameters based on test results.

### Validation and eventual test protocol

- Use deterministic, unaugmented validation preprocessing. Aggregate five frame probabilities into one video probability before calculating primary loss and metrics. Select checkpoints only by video-level validation loss.
- Keep the decision threshold fixed at 0.5 for the planned comparison; do not tune a threshold on test labels. Report accuracy, precision, recall, F1, confusion matrix, Real false-positive count/rate, and per-video predictions, with breakdowns by language prefix and predeclared resolution/quality groups.
- After checkpoint selection, use validation-only paired analyses to compare prediction changes under controlled, label-independent resolution/compression perturbations. Treat them as robustness diagnostics, not proof of shortcut use.
- Keep the existing test split locked: no test frames, labels, or metrics for training, augmentation design, checkpoint selection, or threshold setting. A single final test evaluation should happen only after the V4 protocol and selected checkpoint are frozen and separately approved.

## Recommendation

**Yes: extract additional videos from the existing local dataset before further training**, after duplicate/source-group checks. The unmanifested 200 videos provide 100 examples per class and similar broad language balance, while V3 currently trains on only 140 videos. This is a practical way to increase training diversity without consuming the locked validation/test IDs. It is not a substitute for additional independently sourced identities, and the local 400-video inventory cannot support claims about the full 9.6k dataset.

## Audited artifacts

- [dataset analysis](./dataset_analysis.txt)
- [resolution summary and per-video metadata](./dataset_resolution_analysis.txt) and [dataset_resolution_details.csv](./dataset_resolution_details.csv)
- [duration summary and per-video metadata](./dataset_duration_analysis.txt) and [dataset_duration_details.csv](./dataset_duration_details.csv)
- [FPS summary and per-video metadata](./dataset_fps_analysis.txt) and [dataset_fps_details.csv](./dataset_fps_details.csv)
- [bitrate summary and per-video estimates](./dataset_bitrate_analysis.txt) and [dataset_bitrate_details.csv](./dataset_bitrate_details.csv)
- [training dataset bias analysis](./training_dataset_bias_analysis.txt) and [training_dataset_bias_details.csv](./training_dataset_bias_details.csv)
- [visual bias experiment](./visual_bias_experiment.txt) and [visual_bias_features.csv](./visual_bias_features.csv)
- [dataset_split_original.csv](./dataset_split_original.csv) and [dataset_split_stratified.csv](./dataset_split_stratified.csv)
- [V3 validation error analysis](./v3_validation_error_analysis.md), [V3-A history](./pretrained_visual_training_history_v3_a.json), and [V3-B history](./pretrained_visual_training_history_v3_b.json)
