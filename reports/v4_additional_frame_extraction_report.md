# V4 Additional Frame Extraction Report

Audit time: 2026-12-05 14:23 UTC.

## Extraction method and scope

The proposed V4 CSV contains 335 training videos. The existing V3 manifest already contains 139 videos retained in proposed V4 train; this extraction therefore handled only the **196 additional, unmanifested training videos** (98 Real / 98 Fake). No validation, test, or quarantined video was processed.

The current `preprocessing/frame_extractor.py` `extract_upload_frames` implementation counts decoded frames by sequential decoding, then sequentially decodes again and selects ordinals using `round(i * (N - 1) / 4)` for `i=0..4`. It checks that both passes decode the same number of frames and that all selected frames are returned. This avoids random `CAP_PROP_POS_FRAMES` seeking. The selected ordinals are written per video to `v4_additional_video_validation.csv`. The first and last decoded frames are included, distributing the five samples across the full decoded sequence.

Frames were staged before replacing only the V4 additional-training outputs. The original V3 frame folders were not modified. The frame files use the `dataset_frame_0001.jpg` through `dataset_frame_0005.jpg` convention expected by the V3 training loader. Decoded OpenCV frames are resized to 224x224 and encoded as JPEG; reopened files are RGB. ImageNet normalization remains in the model preprocessing pipeline and was not applied to the saved JPEGs.

## Verification results

- Source videos sequentially decoded and sampled: **196 / 196**.
- Successfully processed: **196**. Failed videos: **0**.
- Real videos: **98**; Fake videos: **98**.
- Frames per successful video: **exactly 5**; total saved frames: **980**.
- Every saved image reopened as JPEG, RGB, 224x224: **980/980**.
- Each source SHA-256 matches `v4_source_video_hashes.csv`; full decode counts agree with the recorded source counts.
- V4 frame directories contain exactly the eligible additional-training video IDs: **196**. Validation, test, and quarantine IDs present: **0**.
- Source group IDs crossing partitions: **0**.

Failures: None.

## Deliverables and limitations

`v4_additional_video_validation.csv` is the row-level source-to-frame mapping, including extraction method, decoded-frame count, selected frame ordinals, source SHA-256, frame dimensions, and status. `v4_dataset_inventory.csv` independently records source membership and frame counts.

This validates decodeability, partition eligibility, file readability, dimensions, and deterministic selection; it does not establish that the frames contain representative content or improve detector accuracy. Training was not run.
