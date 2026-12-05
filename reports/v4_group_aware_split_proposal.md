# V4 group-aware split proposal

## Status and guardrails

This is a **proposed** split for the 400 locally available source videos, not a claim that every source relationship is known or that the data are provenance-independent. It leaves the existing V3 manifest at `reports/dataset_split_stratified.csv` unchanged. All V2/V3 checkpoints, histories, reports, and application files are outside this proposal and were not modified.

No model was trained, no test predictions or metrics were evaluated, and no test video content was inspected for this proposal. Test class and filename-prefix counts below come only from the existing split manifest and source inventory.

The row-level proposal is in [v4_group_assignments_proposed.csv](./v4_group_assignments_proposed.csv). It includes all 400 source videos exactly once. Quarantined rows remain recorded; they are not silently discarded.

## Relationship classifications

Classifications below apply to the **specific pair or candidate edge named**, not to every possible source relationship for either video. Similar appearance does not establish that two clips show the same person. No creator, source URL, person, or recording-session identity was inferred.

| Classification | Evidence and proposal treatment |
|---|---|
| **Confirmed shared recording: 0 pairs** | The all-400 audit found no identical SHA-256 files, no identical sampled-frame pixel pairs, and no identical ordered full decoded sequences among the 32 high-similarity candidates that were fully decoded. Full decoded-sequence equality was not tested exhaustively for all 400, and these checks cannot confirm or exclude a lossy or manipulated derivative. No pair is therefore called confirmed. |
| **Strongly supported shared recording: 2 pairs** | `english_real_Real_2789` / `english_fake_Fake_528` and `english_real_Real_3971` / `english_fake_Fake_1355` show closely aligned scenes and temporal motion over 24 samples. Their durations and frame rates also closely match. Each pair receives one shared V4 group ID and both members are proposed for **train**. This assesses matching recording content, not personal identity. |
| **Possible relationship: 2 pairs** | `arabic_fake_Fake_881` / `arabic_real_Real_2719` is a possible related-source pair based on the earlier screen and matching table/microphone setup; the denser review did not establish the same recording. `english_real_Real_396` / `english_fake_Fake_119` share a similar interior setup, but their sampled gestures do not consistently align. The risky members (`arabic_fake_Fake_881` and `english_real_Real_396`) are quarantined rather than grouped with validation videos. |
| **Similar scene/setup only: 7 pairs** | Arabic: `arabic_real_Real_2654`, `arabic_fake_Fake_24`, and `arabic_fake_Fake_2973` compared with `arabic_real_Real_2719`. German: `german_real_Real_2259` compared with `german_fake_Fake_2430`, `german_fake_Fake_511`, and `german_real_Real_2268`; and `german_real_Real_695` compared with `german_fake_Fake_511`. These are not treated as source groups merely because their settings look alike. The four Arabic validation-adjacent videos are quarantined pending clarification; the German candidates are assigned singleton IDs and all fall within proposed train. |
| **Unrelated: 4 reviewed pairs** | The audit visually disconfirmed these specific links: `arabic_real_Real_199` / `arabic_real_Real_2719`; `arabic_real_Real_2236` / `arabic_fake_Fake_2025`; `german_real_Real_695` / `german_fake_Fake_695`; and `german_fake_Fake_1723` / `german_fake_Fake_2918`. The matching German numeric suffix alone is not evidence of a source relationship. “Unrelated” applies only to each reviewed pair, not to all other candidate links for those files. |
| **Unassessed: 49 perceptual-hash candidates** | The pair CSV contains 64 screening candidates. After the 15 edges above are classified using the audit evidence, 49 remain screening-only or not manually resolved. They are not automatically grouped, and “unassessed” does not mean unrelated. In the proposed assignments, none of these unresolved candidate edges crosses two active model splits: members are in the same proposed split or one endpoint is quarantined. |

The German panel/studio candidates are deliberately **not** joined into one group. Their similar, mostly static imagery supports a scene/setup resemblance but not a common recording. This avoids using background similarity alone as a grouping rule.

## Assignment policy

1. Keep all existing V3 validation and test IDs in their existing partitions. Keep existing training IDs in train except for `arabic_fake_Fake_881`, which is quarantined because it is a possible source-related candidate to validation video `arabic_real_Real_2719`.
2. Add 196 of the 200 videos outside the existing manifest to the proposed V4 training pool. Quarantine the three Arabic outside-manifest candidates and `english_real_Real_396`, which are linked by possible or similar-scene evidence to locked validation videos.
3. Keep each of the two strongly supported English shared-recording pairs together in train.
4. Give every other video a singleton proposed group ID. Possible relationships, similar settings, unrelated screen results, and unresolved pHash candidates do not by themselves create a shared group.
5. Keep the five unresolved videos in a visible `quarantine` partition until provenance review. Do not silently drop them or fold them into training to improve balance.

The singleton IDs are organizational defaults, not proof that each video has an independent creator or source. Pair-level evidence and reasons are recorded in the CSV.

### Quarantined videos

| Video | Label | Existing assignment | Reason |
|---|---|---|---|
| `arabic_fake_Fake_881` | Fake | train | Possible relationship to validation video `arabic_real_Real_2719`; remove from the proposed training pool pending provenance review. |
| `arabic_real_Real_2654` | Real | outside current split | Similar scene/setup to validation video `arabic_real_Real_2719`; do not add to train pending clarification. |
| `arabic_fake_Fake_24` | Fake | outside current split | Similar scene/setup to validation video `arabic_real_Real_2719`; do not add to train pending clarification. |
| `arabic_fake_Fake_2973` | Fake | outside current split | Similar scene/setup to validation video `arabic_real_Real_2719`; do not add to train pending clarification. |
| `english_real_Real_396` | Real | outside current split | Possible relationship to validation video `english_fake_Fake_119`; do not add to train pending provenance review. |

These are not all asserted to be the same source group. Quarantine is a conservative temporary assignment for unresolved validation-adjacent candidates.

## Proposed split size and balance

Counts are computed from the 400-row source inventory and the proposed assignments. `Real/Fake` and language-prefix counts are derived from filenames/inventory labels; language is not independently verified.

| Proposed split | Total | Real | Fake | Arabic (R/F) | English (R/F) | German (R/F) | Hindi (R/F) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 335 | 168 | 167 | 44 / 43 (87) | 48 / 48 (96) | 36 / 37 (73) | 40 / 39 (79) |
| Validation | 30 | 15 | 15 | 4 / 4 (8) | 4 / 5 (9) | 3 / 3 (6) | 4 / 3 (7) |
| Test | 30 | 15 | 15 | 4 / 4 (8) | 5 / 4 (9) | 3 / 4 (7) | 3 / 3 (6) |
| Quarantine | 5 | 2 | 3 | 1 / 3 (4) | 1 / 0 (1) | 0 / 0 (0) | 0 / 0 (0) |
| **Total** | **400** | **200** | **200** | **53 / 54 (107)** | **58 / 57 (115)** | **42 / 44 (86)** | **47 / 45 (92)** |

Training is nearly class-balanced (168 Real / 167 Fake), and all four filename-language groups remain represented. Validation and test retain their original 15/15 class balance and IDs. The five quarantined videos are kept out of the model splits, not deleted.

## Constraint checks performed

The generated assignment CSV was checked against the source inventory and existing manifest:

- Exactly 400 unique source IDs are represented, with labels and filename language prefixes matching the inventory.
- All 30 existing validation IDs and all 30 existing test IDs retain their current proposed partitions.
- The two strongly supported shared-recording pairs have one group ID each and both members are assigned to train.
- The only existing train video reassigned in this proposal is `arabic_fake_Fake_881`, now quarantined. The other 139 current train videos remain in train.
- All 196 non-quarantined videos outside the existing manifest are assigned to train.
- All 49 unresolved pHash-only candidate edges have no endpoints in two different active proposed splits. The two candidate edges that still span active partitions were visually reviewed and classified as unrelated: `arabic_real_Real_199` / `arabic_real_Real_2719` and `arabic_real_Real_2236` / `arabic_fake_Fake_2025`.

These are structural and evidence-table checks, not proof that the split is free of every source or identity overlap. In particular, the second unrelated pair crosses the retained train/test boundary, but the source audit disconfirmed its visual relationship; no model predictions or test metrics were used.

## Remaining uncertainty and readiness

The dataset has no verified original-source IDs, creator identities, recording-session IDs, source URLs, or manipulation-pair metadata. Filename language prefixes and class labels are not provenance. The duplicate audit used a permissive pHash screen, and only selected candidates received dense manual review. A source relationship can be missed by hashing or visual sampling, while a recurring program set can create a false candidate.

The current frame extraction covers only the existing 200 manifest videos. The 196 additional videos proposed for train still require the same deterministic frame extraction and a final exact/perceptual duplicate check on the resulting inputs before training. Any newly discovered relationship that touches validation or test must be reviewed and reflected in a new proposal version; do not alter the V3 manifest.

**Recommendation:** This proposal is a reasonable conservative draft for V4 planning and preserves class/language balance while keeping the two strongest recording pairs together. It is not yet a definitive or fully provenance-validated split. Keep the five named videos quarantined, seek source metadata, and repeat duplicate checks after extraction before approving the V4 training manifest.
