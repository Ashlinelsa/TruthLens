# V4 Dataset Bias Comparison

Audit time: 2026-12-05 14:23 UTC.

This comparison is descriptive and limited to the training partition. V3 is the existing 140-video training split; V4 is the proposed 335-video training split (139 retained V3 train videos plus 196 additional videos). No validation/test samples are included in training. Source resolution, FPS, and duration use the existing source metadata; brightness and contrast are measured from each video's five stored 224x224 training frames as grayscale mean and standard deviation, then averaged per video.

| Metric | Unit | V3 Real | V3 Fake | V3 absolute gap | V4 Real | V4 Fake | V4 absolute gap |
|---|---|---:|---:|---:|---:|---:|---:|
| Resolution area | MP | 1.7168 | 1.0898 | 0.6270 | 1.7525 | 1.1730 | 0.5795 |
| Aspect ratio | width/height | 1.3965 | 1.2570 | 0.1395 | 1.3398 | 1.2742 | 0.0656 |
| Grayscale brightness | 0-255 | 90.4474 | 95.9475 | 5.5000 | 91.4374 | 87.7005 | 3.7369 |
| Grayscale contrast (std) | 0-255 | 54.3247 | 58.2588 | 3.9340 | 55.7958 | 56.1184 | 0.3226 |
| Frame rate | frames/s | 26.4903 | 26.4815 | 0.0088 | 26.2706 | 26.2479 | 0.0226 |
| Duration | seconds | 15.2330 | 22.0353 | 6.8023 | 13.6526 | 21.3428 | 7.6902 |

## Additional checks

- **Exact 512x512 resolution:** V3 train Real 0/70, Fake 24/70; V4 train Real 0/168, Fake 51/167. This remains Fake-only; its share among Fake training videos falls from 34.3% to 30.5%, but there is still no Real counterpart.
- **Language prefixes (filename metadata, not verified speech language):**
  - arabic: V3 Real/Fake 18/19; V4 Real/Fake 44/43.
  - english: V3 Real/Fake 22/21; V4 Real/Fake 48/48.
  - german: V3 Real/Fake 15/15; V4 Real/Fake 36/37.
  - hindi: V3 Real/Fake 15/15; V4 Real/Fake 40/39.

- **Codec:** The prior source-container audit found H.264 in 399/400 source videos and one HEVC video. All V3 training videos were H.264; the V4 training set includes one Fake HEVC source (`hindi_fake_Fake_1265`) and 334 H.264 sources (168 Real / 166 Fake). This single class-specific exception persists.
- **Class balance:** V3 train is 70/70; proposed V4 train is 168 Real / 167 Fake. The 196 added videos are balanced 98/98.

## Assessment

The mean resolution-area and aspect-ratio gaps narrow in the proposed V4 training set, and the measured grayscale brightness/contrast gaps are shown above. The FPS gap remains small but changes slightly; the duration gap increases, so the expansion does not uniformly reduce recording-condition differences. The 512x512 Fake-only subset and single Fake HEVC example remain class-specific cues. Language-prefix distributions are close to class-balanced in both splits.

These are dataset statistics, not evidence that any feature causes model errors or that V4 improves accuracy. The audit's source-group proposal prevents assigned groups crossing partitions, but singleton groups and unresolved near-duplicate candidates do not prove source independence. Labels were not changed, difficult examples were not removed, and no training or evaluation was run.
