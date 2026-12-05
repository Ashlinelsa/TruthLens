# V3 validation error analysis

## Scope and method

- Validation split only: 30 videos (15 Real, 15 Fake). Test rows were skipped before their labels, frame folders, or metadata were accessed. No test predictions, frames, or metrics were opened.
- The V3 run artifacts contain aggregate validation metrics but no per-video prediction files. Predictions were regenerated from the selected V3-A and V3-B checkpoints using only the five validation frames per video and deterministic 224x224 ImageNet preprocessing.
- The five frame-level Fake probabilities were averaged per video. The fixed 0.5 cutoff was used. Probability variation is population standard deviation and range across the five frames.
- Source metadata (resolution, aspect ratio, file size, duration, FPS) was read only for validation source videos. Brightness is grayscale mean; contrast is grayscale standard deviation; sharpness is grayscale Laplacian variance; color values are RGB channel means on extracted 224x224 frames.
- Recomputed results match both saved best-checkpoint confusion matrices and Real false-positive counts. Group statistics are descriptive; no significance or causal tests were performed.

## Selected checkpoint results

| Model | Best epoch | Video validation loss | Accuracy | Precision | Recall | F1 | Confusion matrix [ [TN,FP], [FN,TP] ] | Real FP | Real FPR |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| V3-A | 1 | 0.6106 | 0.567 | 0.571 | 0.533 | 0.552 | `[[9, 6], [7, 8]]` | 6/15 | 40.0% |
| V3-B | 1 | 0.6346 | 0.633 | 0.625 | 0.667 | 0.645 | `[[9, 6], [5, 10]]` | 6/15 | 40.0% |

## Error overlap and video IDs

- Misclassified by both (11): arabic_fake_Fake_2133, arabic_fake_Fake_2724, arabic_real_Real_22, arabic_real_Real_2719, english_fake_Fake_119, english_fake_Fake_2235, english_fake_Fake_345, english_real_Real_1289, hindi_real_Real_1912, hindi_real_Real_857, hindi_real_Real_95
- Misclassified by V3-A only (2): english_fake_Fake_3923, hindi_fake_Fake_1419
- Misclassified by V3-B only (0): None
- Correct by both (17): arabic_fake_Fake_2285, arabic_fake_Fake_701, arabic_real_Real_1379, arabic_real_Real_2169, english_fake_Fake_2108, english_real_Real_1312, english_real_Real_16, english_real_Real_3453, german_fake_Fake_1856, german_fake_Fake_2138, german_fake_Fake_714, german_real_Real_2314, german_real_Real_2640, german_real_Real_912, hindi_fake_Fake_1718, hindi_fake_Fake_371, hindi_real_Real_2478

### Real validation videos predicted Fake

- V3-A (6): arabic_real_Real_22, arabic_real_Real_2719, english_real_Real_1289, hindi_real_Real_1912, hindi_real_Real_857, hindi_real_Real_95
- V3-B (6): arabic_real_Real_22, arabic_real_Real_2719, english_real_Real_1289, hindi_real_Real_1912, hindi_real_Real_857, hindi_real_Real_95

### Fake validation videos predicted Real

- V3-A (7): arabic_fake_Fake_2133, arabic_fake_Fake_2724, english_fake_Fake_119, english_fake_Fake_2235, english_fake_Fake_345, english_fake_Fake_3923, hindi_fake_Fake_1419
- V3-B (5): arabic_fake_Fake_2133, arabic_fake_Fake_2724, english_fake_Fake_119, english_fake_Fake_2235, english_fake_Fake_345

## Category-level property comparisons

Means are shown (resolution includes the median); the CSV contains means and medians for every property.

| Model | Category | n | Resolution MP mean (median) | Aspect ratio | File MB | Duration s | Brightness | Contrast | Sharpness Laplacian variance | RGB means | Video Fake prob | Frame-probability SD | Frame-probability range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| V3-A | correctly_classified_real | 9 | 2.19 (2.07) | 1.58 | 3.18 | 12.67 | 89.4 | 65.8 | 3268.5 | 91.7/86.8/96.6 | 0.305 | 0.048 | 0.135 |
| V3-A | false_positive_real | 6 | 1.34 (1.29) | 1.15 | 4.59 | 18.67 | 133.6 | 57.5 | 2958.7 | 143.8/129.1/130.2 | 0.658 | 0.060 | 0.169 |
| V3-A | correctly_classified_fake | 8 | 0.34 (0.26) | 0.97 | 2.94 | 29.61 | 98.5 | 54.4 | 634.1 | 120.3/92.4/72.6 | 0.869 | 0.017 | 0.051 |
| V3-A | false_negative_fake | 7 | 2.02 (2.07) | 1.44 | 3.35 | 12.61 | 62.7 | 50.0 | 2639.0 | 63.1/60.2/74.0 | 0.365 | 0.070 | 0.189 |
| V3-B | correctly_classified_real | 9 | 2.19 (2.07) | 1.58 | 3.18 | 12.67 | 89.4 | 65.8 | 3268.5 | 91.7/86.8/96.6 | 0.358 | 0.063 | 0.176 |
| V3-B | false_positive_real | 6 | 1.34 (1.29) | 1.15 | 4.59 | 18.67 | 133.6 | 57.5 | 2958.7 | 143.8/129.1/130.2 | 0.738 | 0.062 | 0.171 |
| V3-B | correctly_classified_fake | 10 | 0.83 (0.26) | 1.05 | 3.01 | 25.30 | 97.9 | 57.1 | 824.8 | 113.6/93.0/82.0 | 0.875 | 0.029 | 0.080 |
| V3-B | false_negative_fake | 5 | 1.71 (2.07) | 1.47 | 3.39 | 14.43 | 49.4 | 42.9 | 3059.6 | 53.6/46.0/55.9 | 0.360 | 0.068 | 0.192 |

## Findings: evidence versus hypotheses

- Both models made the same six Real-to-Fake errors; the false-positive set is identical. Both have a 40% Real false-positive rate at the fixed 0.5 cutoff.
- Eleven videos are misclassified by both models. V3-A alone misclassifies two additional Fake videos; V3-B has no errors unique to it. V3-B reduces false negatives from seven to five but does not reduce false positives.
- Shared Real false positives have lower mean original resolution than correctly classified Real videos (1.343 MP vs 2.192 MP; medians 1.295 vs 2.074 MP). Fake false negatives also have higher mean resolution than correctly classified Fake videos (V3-A: 2.019 vs 0.344 MP; V3-B: 1.710 vs 0.833 MP).
- This direction is consistent with the training-only resolution disparity documented in the existing training-bias report: Real mean resolution 1.717 MP versus Fake 1.090 MP. This is evidence of an association between resolution and these validation errors, not proof either model uses resolution as a shortcut.
- Shared Real false positives are brighter on average than correctly classified Real videos (grayscale mean 133.6 vs 89.4) and have lower contrast (57.5 vs 65.8). Fake false negatives are darker than correctly classified Fake videos (V3-A 62.7 vs 98.5; V3-B 49.4 vs 97.9). RGB means show the same brightness separation. These are associations in small, content-dependent groups.
- Real false positives have larger mean files and longer durations than correctly classified Real videos (4.59 MB/18.67 s vs 3.18 MB/12.67 s). False-negative Fake videos are shorter on average than correctly classified Fake videos (V3-A 12.61 s vs 29.61 s; V3-B 14.43 s vs 25.30 s). The classifier receives frames, not file size or duration; these metadata are potential correlates, not model inputs.
- False-negative Fake videos show greater mean frame-probability variation than correctly classified Fake videos (V3-A 0.070 vs 0.017; V3-B 0.068 vs 0.029), suggesting more frame sensitivity in those groups.

### Interpretation limits

- **Resolution shortcut: plausible concern, not established causation.** The training-label resolution disparity and validation error-group direction agree, but there are only 15 videos per actual class and multiple correlated video properties.
- **Compression shortcut: inconclusive.** File size and duration differ between groups, but file size also depends on duration, audio, codec, and container. Codec and direct video bitrate were not measured. Sharpness is only a Laplacian-variance proxy and does not isolate compression.
- **Brightness/color shortcut: possible association, not proof.** Errors correlate with brighter Real false positives and darker Fake false negatives, but scene content, lighting, camera, and source may explain these differences.
- No deployment recommendation is made. This is validation-only descriptive analysis and does not establish authenticity or manipulation.

No model, threshold, checkpoint, deployed application, or test data was changed or evaluated.
