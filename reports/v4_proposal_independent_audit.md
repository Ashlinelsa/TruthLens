# Independent audit of the V4 group-aware split proposal

Audit date: 2026-12-04

## Scope and method

This is a read-only audit of:

- `v4_group_aware_split_proposal.md`
- `v4_group_assignments_proposed.csv`
- `v4_duplicate_source_group_candidates.csv`
- `v4_source_group_manual_review.md`
- `v4_source_video_hashes.csv`
- `dataset_split_stratified.csv`

The proposal CSV was independently joined by normalized video ID to the source-hash inventory and existing manifest. Labels, filename language prefixes, proposed assignments, group IDs, and all 49 candidate rows marked `not_manually_reviewed` were checked directly. No model or checkpoint was loaded, no test video content was inspected, and no test predictions or metrics were used. The existing V3 manifest and proposed assignment CSV were not modified.

## Findings

### Inventory and row correctness - PASS

- The source inventory has 400 rows and 400 unique source IDs.
- The proposal has 400 rows and 400 unique IDs; its ID set exactly matches the source inventory.
- Every proposed label matches the source inventory and the Real/Fake token in the source filename.
- Every proposed language value matches the initial filename prefix (`arabic`, `english`, `german`, or `hindi`). This validates the filename-derived field, not the actual spoken language.
- All 200 source IDs in the V3 manifest have labels consistent with the source inventory's `0 = Real`, `1 = Fake` mapping.

### Existing validation/test assignments - PASS

All 30 V3 validation IDs remain assigned to proposed `validation`, and all 30 V3 test IDs remain assigned to proposed `test`. The V3 split CSV was not changed. The 139 current train videos other than `arabic_fake_Fake_881` remain in proposed train; that one video is quarantined.

### Strongly supported English recording groups - PASS

Both multi-video group IDs contain exactly the expected pair, and every member is proposed for train:

| Group ID | Members | Proposed split |
|---|---|---|
| `V4-G-EN-2789-528` | `english_real_Real_2789`, `english_fake_Fake_528` | train |
| `V4-G-EN-3971-1355` | `english_real_Real_3971`, `english_fake_Fake_1355` | train |

This agrees with the focused review's matching temporal scene progression. It does not assert that the videos depict the same person.

### Group IDs and quarantine - PASS

- Exactly two group IDs have more than one member. Each is one of the strongly supported English pairs above.
- All other videos have individual singleton IDs. No unrelated pair is combined by a shared group ID, and similar studio backgrounds alone are not used to form groups.
- The five named quarantine videos are all assigned `quarantine`, not train, validation, or test:
  - `arabic_fake_Fake_881`
  - `arabic_real_Real_2654`
  - `arabic_fake_Fake_24`
  - `arabic_fake_Fake_2973`
  - `english_real_Real_396`

### Independently recalculated class and language distributions

Counts below were recomputed from all 400 proposal CSV rows. Language is the filename prefix; labels are the CSV's Real/Fake values.

| Proposed split | Total | Real | Fake | Arabic (R/F) | English (R/F) | German (R/F) | Hindi (R/F) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 335 | 168 | 167 | 44 / 43 (87) | 48 / 48 (96) | 36 / 37 (73) | 40 / 39 (79) |
| Validation | 30 | 15 | 15 | 4 / 4 (8) | 4 / 5 (9) | 3 / 3 (6) | 4 / 3 (7) |
| Test | 30 | 15 | 15 | 4 / 4 (8) | 5 / 4 (9) | 3 / 4 (7) | 3 / 3 (6) |
| Quarantine | 5 | 2 | 3 | 1 / 3 (4) | 1 / 0 (1) | 0 / 0 (0) | 0 / 0 (0) |
| **Total** | **400** | **200** | **200** | **53 / 54 (107)** | **58 / 57 (115)** | **42 / 44 (86)** | **47 / 45 (92)** |

The distributions in the proposal report are correct. Train is class-balanced to within one video; validation and test retain 15 Real / 15 Fake.

## Relationship evidence: confirmed versus uncertain

These are pair-level conclusions, not labels of a video's identity or provenance.

| Evidence class | Independent audit conclusion |
|---|---|
| Confirmed shared recording | **None established.** The source audit reports zero exact SHA-256 duplicates and zero identical decoded frame sequences among 32 fully decoded candidates. This does not exclude manipulated or re-encoded derivatives, and full-sequence comparison was not exhaustive across all 400. |
| Strongly supported shared recording | The two English pairs above. They are correctly grouped and co-assigned to train. |
| Possible relationship | `arabic_fake_Fake_881` / `arabic_real_Real_2719` and `english_real_Real_396` / `english_fake_Fake_119`. The proposed quarantine removes the at-risk candidate from active training while retaining the current validation member. The exact source relation remains unverified. |
| Similar scene/setup only | Three Arabic scene comparisons to `arabic_real_Real_2719`, and the four German studio/setup comparisons listed in the proposal. Their singleton group IDs correctly avoid asserting a shared recording based only on backgrounds or recurring sets. |
| Unrelated, for the specific reviewed pair only | The four visually disconfirmed pairs listed in the proposal. Two of these cross active proposed partitions: `arabic_real_Real_199` (train) / `arabic_real_Real_2719` (validation), and `arabic_real_Real_2236` (train) / `arabic_fake_Fake_2025` (test). The prior visual review disconfirmed both candidate links. No model test result was used. |
| Unverified pHash candidates | All 49 candidates marked `not_manually_reviewed` in the candidate CSV were enumerated below. A perceptual-hash tier is a screening result, not evidence that the files share a source. |

## Independent review of all 49 unassessed pHash candidates

Each row below was joined to both proposed assignment rows. `Train/train` means both endpoints are in the same active partition. `Quarantine/...` means at least one endpoint is excluded from all active partitions. **No row has endpoints split between train and validation or between train and test.** Thus none of these 49 unassessed edges currently creates a proposed train-validation or train-test conflict.

| # | Candidate pair | Proposed assignment(s) | Boundary result |
|---:|---|---|---|
| 1 | `arabic_fake_Fake_174` / `hindi_fake_Fake_2035` | train / train | Same active split |
| 2 | `arabic_fake_Fake_174` / `hindi_fake_Fake_2421` | train / train | Same active split |
| 3 | `arabic_fake_Fake_228` / `arabic_fake_Fake_74` | train / train | Same active split |
| 4 | `arabic_fake_Fake_24` / `arabic_fake_Fake_2973` | quarantine / quarantine | Both excluded |
| 5 | `arabic_fake_Fake_2973` / `arabic_fake_Fake_881` | quarantine / quarantine | Both excluded |
| 6 | `arabic_fake_Fake_2991` / `arabic_fake_Fake_348` | train / train | Same active split |
| 7 | `arabic_real_Real_199` / `arabic_fake_Fake_24` | train / quarantine | Quarantine protects boundary |
| 8 | `arabic_real_Real_199` / `arabic_fake_Fake_283` | train / train | Same active split |
| 9 | `arabic_real_Real_199` / `arabic_fake_Fake_2973` | train / quarantine | Quarantine protects boundary |
| 10 | `arabic_real_Real_199` / `arabic_fake_Fake_881` | train / quarantine | Quarantine protects boundary |
| 11 | `arabic_real_Real_199` / `arabic_real_Real_2654` | train / quarantine | Quarantine protects boundary |
| 12 | `arabic_real_Real_199` / `arabic_real_Real_514` | train / train | Same active split |
| 13 | `arabic_real_Real_2654` / `arabic_fake_Fake_24` | quarantine / quarantine | Both excluded |
| 14 | `arabic_real_Real_2654` / `arabic_fake_Fake_2973` | quarantine / quarantine | Both excluded |
| 15 | `arabic_real_Real_2654` / `arabic_fake_Fake_881` | quarantine / quarantine | Both excluded |
| 16 | `arabic_real_Real_2654` / `arabic_real_Real_514` | quarantine / train | Quarantine protects boundary |
| 17 | `arabic_real_Real_514` / `arabic_fake_Fake_283` | train / train | Same active split |
| 18 | `english_real_Real_3242` / `english_fake_Fake_2508` | train / train | Same active split |
| 19 | `german_fake_Fake_1466` / `german_fake_Fake_349` | train / train | Same active split |
| 20 | `german_fake_Fake_2430` / `german_fake_Fake_282` | train / train | Same active split |
| 21 | `german_fake_Fake_2430` / `german_fake_Fake_511` | train / train | Same active split |
| 22 | `german_fake_Fake_2430` / `hindi_fake_Fake_2` | train / train | Same active split |
| 23 | `german_fake_Fake_2430` / `hindi_fake_Fake_667` | train / train | Same active split |
| 24 | `german_fake_Fake_282` / `german_fake_Fake_511` | train / train | Same active split |
| 25 | `german_fake_Fake_282` / `hindi_fake_Fake_2` | train / train | Same active split |
| 26 | `german_fake_Fake_282` / `hindi_fake_Fake_667` | train / train | Same active split |
| 27 | `german_fake_Fake_511` / `hindi_fake_Fake_1045` | train / train | Same active split |
| 28 | `german_fake_Fake_511` / `hindi_fake_Fake_2` | train / train | Same active split |
| 29 | `german_fake_Fake_511` / `hindi_fake_Fake_667` | train / train | Same active split |
| 30 | `german_real_Real_1791` / `german_real_Real_2251` | train / train | Same active split |
| 31 | `german_real_Real_2259` / `german_fake_Fake_282` | train / train | Same active split |
| 32 | `german_real_Real_2259` / `german_real_Real_695` | train / train | Same active split |
| 33 | `german_real_Real_2259` / `hindi_fake_Fake_1045` | train / train | Same active split |
| 34 | `german_real_Real_2259` / `hindi_fake_Fake_2` | train / train | Same active split |
| 35 | `german_real_Real_2259` / `hindi_fake_Fake_667` | train / train | Same active split |
| 36 | `german_real_Real_2268` / `german_fake_Fake_2430` | train / train | Same active split |
| 37 | `german_real_Real_2268` / `german_fake_Fake_282` | train / train | Same active split |
| 38 | `german_real_Real_2268` / `german_fake_Fake_511` | train / train | Same active split |
| 39 | `german_real_Real_2268` / `german_real_Real_695` | train / train | Same active split |
| 40 | `german_real_Real_2268` / `hindi_fake_Fake_2` | train / train | Same active split |
| 41 | `german_real_Real_2268` / `hindi_fake_Fake_667` | train / train | Same active split |
| 42 | `german_real_Real_2978` / `hindi_fake_Fake_1045` | train / train | Same active split |
| 43 | `german_real_Real_695` / `german_fake_Fake_2430` | train / train | Same active split |
| 44 | `german_real_Real_695` / `german_fake_Fake_282` | train / train | Same active split |
| 45 | `german_real_Real_695` / `hindi_fake_Fake_2` | train / train | Same active split |
| 46 | `german_real_Real_695` / `hindi_fake_Fake_667` | train / train | Same active split |
| 47 | `hindi_fake_Fake_2` / `hindi_fake_Fake_667` | train / train | Same active split |
| 48 | `hindi_real_Real_1689` / `hindi_real_Real_2407` | train / train | Same active split |
| 49 | `hindi_real_Real_2113` / `hindi_fake_Fake_2378` | train / train | Same active split |

The screen includes strong, moderate, and weak pHash bands among these rows. Those bands do not change the result: the pairs remain unverified source relationships unless independently reviewed. The ten edges touching quarantine do not connect two active partitions; the remaining 39 edges are entirely within train.

## Limitations and required pre-training actions

1. **Keep the five quarantine assignments.** Do not move them into train, validation, or test until their validation-adjacent source candidates are resolved or explicitly accepted in a separately reviewed split revision.
2. **Generate the immutable V4 manifest from this proposal and rerun these checks on that exact file.** The proposal CSV itself is not the final training manifest.
3. **Extract deterministic frames for the 196 newly proposed training videos and rerun exact/perceptual duplicate checks against all train, validation, and test inputs.** The current evidence is primarily source-video based; newly extracted inputs may reveal relationships not visible in the existing samples.
4. **Preserve V3 artifacts and the locked test partition.** Any newly discovered candidate touching validation or test must be reviewed before training; do not use test predictions or metrics to resolve it.
5. **Treat residual provenance risk as unresolved.** There are no reliable source-video, creator, person, or recording-session IDs. The 49 screened candidates are co-assigned safely under this proposal, but their relationships are not established; source overlap outside the candidate screen also cannot be ruled out.

The audit did not find a structural assignment failure. The unresolved issue is the completeness of source provenance, not class/language balance or a detected unassessed edge crossing an active proposed partition.

## Verdict

**PASS WITH LIMITATIONS**

The requested inventory, label/language, partition, group-ID, quarantine, and distribution checks pass. Both strongly supported groups are entirely in train, no group ID combines unrelated videos, and none of the 49 unassessed pHash candidates crosses proposed train-validation or train-test partitions. Before V4 training, freeze a new V4 manifest from the proposal, keep the five videos quarantined, and rerun duplicate/source-group checks after extracting the 196 additional training videos. Provenance cannot be certified from the available metadata, so this is not a guarantee of identity-level independence.
