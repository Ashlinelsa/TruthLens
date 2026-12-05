# V4 duplicate and source-group leakage audit

## Scope and method

This was a read-only audit of all 400 original MP4 files under `datasets/deepfake-video-9.6k/Real` and `datasets/deepfake-video-9.6k/Fake`. It did not train or evaluate a model, inspect model test predictions, change any split, or modify application code, checkpoints, or thresholds.

- SHA-256 was computed over every complete file.
- Ten frames were decoded per video at evenly spaced positions from 10% through 90% of the video. Their exact decoded pixel hashes were compared across files.
- A 64-bit DCT perceptual hash was computed for each sampled frame. Pairwise frame distances were matched one-to-one using minimum-cost assignment, without requiring identical clip lengths or temporal alignment. The screen retained pairs with at least 8 of 10 matched frames at Hamming distance 12 or lower. This permissive screen is for candidate generation, not a duplicate verdict.
- Contact sheets were visually reviewed for candidates involving current validation/test boundaries, strong cross-class matches, and the same-numeric-suffix example. Review considered scene, background, framing, and recording setup. It did not use face embeddings or verify personal identity.
- All frames in 32 high-similarity candidate videos were fully decoded and their ordered frame-pixel hash sequences compared. This check can establish exact decoded equality for those files, but lossy re-encodes and manipulated versions need not have identical pixels.

The existing manifest assigns 200 videos to train/validation/test (140/30/30); the other 200 are labeled `outside_current_split` below. No split CSV was changed.

## Confirmed duplicate results

| Check | Result |
|---|---|
| Exact whole-file SHA-256 duplicate groups | **0** across 400 files |
| Identical decoded sampled frames at any sampled position | **0** matching file pairs |
| Identical full decoded frame sequences | **0** among the 32 fully decoded candidate videos |
| Perceptual-hash screening candidates | 63 pairs: 17 strong, 19 additional moderate, and 27 weak-only candidates |

Thus, no exact duplicate files were found, no files shared exact sampled-frame pixels, and no identical full decoded sequence was found among the 32 candidate videos that were fully decoded. Full-sequence equality was not exhaustively tested for all 400 videos. The perceptual screen deliberately includes false positives; it must not be interpreted as 63 duplicate groups. The complete pair-level screening output and manual-review notes are in [v4_duplicate_source_group_candidates.csv](./v4_duplicate_source_group_candidates.csv). SHA-256 and sampled-frame indices for every source are in [v4_source_video_hashes.csv](./v4_source_video_hashes.csv).

## Visually supported related-source candidates

These are source/scene relationships, not byte-identical duplicates. They are reported conservatively because filenames do not provide verified person or source-video IDs.

| Candidate group or pair | Current assignments | Evidence and assessment | Leakage implication |
|---|---|---|---|
| `arabic_real_Real_2719` and `arabic_fake_Fake_881` | Real: validation; Fake: train | The pHash screen flagged the pair (7/10 assigned frames at Hamming distance <=8); visual review shows the same desk, neutral background, camera framing, and apparent on-screen speaker. This is a **high-confidence related-source/paired-content candidate**, not an exact duplicate or verified identity. | **Existing train-validation source-group concern.** Do not silently move either video. For a new V4 training manifest, quarantine the train member pending group-level review, or create an explicitly approved group-safe split. |
| `arabic_real_Real_2654`, `arabic_fake_Fake_24`, `arabic_fake_Fake_2973` relative to `arabic_real_Real_2719` | All three: outside current split; reference Real: validation | Sampled frames show a closely matching desk, background, and camera setup. They may share the same source/person or recording setup; identity and exact source clip are unverified. | **Do not add these three to train yet.** They could bring the validation source group into training. |
| `english_real_Real_396` and `english_fake_Fake_119` | Real: outside current split; Fake: validation | Sampled frames closely match the room, framing, and apparent speaker/scene. This is a **probable related-source candidate**, not an identity determination. | **Do not add `english_real_Real_396` to train yet.** It may overlap the validation source. |
| `english_real_Real_2789` and `english_fake_Fake_528` | Real: train; Fake: outside current split | Near-identical sampled stage scene and motion; likely a related Real/Fake source pair. | If the Fake video is added, both are in train. No current validation/test boundary is indicated by this pair. |
| `english_real_Real_3971` and `english_fake_Fake_1355` | Real: outside current split; Fake: train | Near-identical sampled stage scene and composition; likely a related Real/Fake source pair. | If the Real video is added, both are in train. No current validation/test boundary is indicated by this pair. |
| German panel/studio candidates: `german_real_Real_2259` with `german_fake_Fake_2430`, `german_fake_Fake_511`, and `german_real_Real_2268`; `german_real_Real_695` also resembles the `german_fake_Fake_511` studio scene | Real_2259 and Real_695: train; other listed videos: outside current split | Samples show a strongly similar panel/studio scene and set. This may be shared program/source footage or simply a recurring recording environment; it is not established as one identity or one source clip. | Keep these related candidates together in train if used. No validation/test member was identified in this visually reviewed studio cluster. |

The cross-boundary Arabic group is the clearest existing split concern. The English and additional Arabic candidates mean the 200 outside videos should not all be assigned to training without review.

## Screen candidates not supported by visual review

- `arabic_real_Real_199` versus `arabic_real_Real_2719` passed the permissive pHash screen, but the reviewed samples show different scenes and backgrounds. This is a screen false positive; no source-group link is supported.
- `arabic_real_Real_2236` (train) versus `arabic_fake_Fake_2025` (test) had only a weak pHash match. The reviewed samples show different broadcast scenes and backgrounds. No related source is supported by this evidence; no test prediction or metric was inspected.
- `german_real_Real_695` and `german_fake_Fake_695` share a numeric suffix, but their sampled scenes and backgrounds differ. The suffix alone does not establish a pair.
- `german_fake_Fake_1723` versus `german_fake_Fake_2918` was a strong pHash screen result, but review shows different content (a panel scene versus a monochrome close-up), illustrating that a perceptual-hash match is not proof of duplication.

## Split-boundary summary

- **Train/validation:** one high-confidence related-source candidate: `arabic_fake_Fake_881` (train) and `arabic_real_Real_2719` (validation).
- **Validation/outside-current-split:** three Arabic candidates (`arabic_real_Real_2654`, `arabic_fake_Fake_24`, `arabic_fake_Fake_2973`) and one English candidate (`english_real_Real_396`) have visual evidence warranting quarantine until reviewed.
- **Train/outside-current-split:** related-source candidates exist in English and the German studio group. If those outside videos are added, they would be co-located with the related train videos.
- **Train/test:** one weak screen candidate was visually disconfirmed. No visually supported duplicate/source group crossing the current test boundary was found in the reviewed candidates.

## Can the additional 200 videos be used for training?

**Not safely as an undifferentiated batch.** Four outside videos should be held out pending source-group review because they appear related to locked validation videos:

- `arabic_real_Real_2654`
- `arabic_fake_Fake_24`
- `arabic_fake_Fake_2973`
- `english_real_Real_396`

Separately, `arabic_fake_Fake_881` is already assigned to train but appears related to validation video `arabic_real_Real_2719`. Do not silently reassign it. Before V4 training, either exclude it from the V4 training manifest or explicitly redesign the affected group assignment in a new, reviewed split version; preserve the existing split files.

The other **196** outside videos have no visually supported link to validation/test from this screen, but this is not a guarantee of identity-level independence. The manifest contains no source/person/session IDs, and perceptual hashing cannot detect every shared person or related recording. Keep all known related videos in one split, compare exact and perceptual duplicates again after frame extraction, and quarantine unresolved candidates rather than treating “not detected” as “independent.”

No test predictions, labels for model evaluation, or test metrics were used. This source-group audit does identify one possible existing train-validation overlap; it does not assess the model’s performance on either video.
