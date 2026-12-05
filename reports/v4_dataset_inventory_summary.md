# V4 Dataset Inventory Summary

Audit time: 2026-12-05 14:23 UTC.

## Inventory and proposal counts

- Locally available source videos: **400** (200 Real, 200 Fake).
- Total source size: **1,536,209,419 bytes**.
- V4 proposal: **335 train**, **30 validation**, **30 test**, **5 quarantined**.
- Proposed V4 training class counts: **168 Real / 167 Fake**.
- V3 manifest: **140 train / 30 validation / 30 test**.
- Retained from V3 training: **139**; additional eligible training videos: **196** (98 Real / 98 Fake).
- Existing V3 train video(s) assigned to quarantine: arabic_fake_Fake_881.

## Integrity checks

- Proposal IDs: 400; missing local source files: **0**; unassigned local source files: **0**.
- SHA-256 and file-size checks against `v4_source_video_hashes.csv`: **0 hash mismatches**, **0 size mismatches**; duplicate-content groups: **0**.
- Source labels match the class directory and proposal; filename language prefixes match proposal metadata for **400/400** sources. Language is filename metadata only, not a verified spoken-language label.
- Proposed source groups crossing partitions: **0**. The grouping audit does not prove that unlinked videos are independent.
- V3 validation/test assignments preserved by the proposal: **True**.

## V4 additional training frames

- Sequentially re-extracted and verified: **196 videos** (98 Real / 98 Fake), **980 JPEGs**, five per video.
- Missing/corrupt extraction outputs: **0**. Validation, test, and quarantined sources are absent from `datasets\v4_frames`.
- The full row-level mapping, source hashes, selected decoded-frame ordinals, and frame checks are in `v4_additional_video_validation.csv` and `v4_dataset_inventory.csv`.

## Language-prefix counts in the proposal

| Prefix | Real | Fake | Total |
|---|---:|---:|---:|
| arabic | 53 | 54 | 107 |
| english | 58 | 57 | 115 |
| german | 42 | 44 | 86 |
| hindi | 47 | 45 | 92 |

The table is over the complete proposal. The detailed CSV supplies split-level assignments. No videos, labels, splits, checkpoints, or thresholds were changed. No training was run.
