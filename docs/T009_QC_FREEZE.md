# T009-A frozen QC and duplicate-cluster rule

Frozen in `configs/dataset_qc.toml` before sampling. Model routing is not used.

## Normalization

1. Unicode NFKC.
2. Casefold.
3. Collapse all whitespace to a single space and strip.

Word counts use NFKC + whitespace collapse + split on spaces (case preserved for length).

## Leakage

Unicode word-boundary, case-insensitive matches against the frozen category lists in `configs/dataset_qc.toml`. Neutrals are checked against the union of those lists and the shared affect stop list.

## Exact duplicates

`sha256` of the normalized narrative, globally across topics and categories. Extra copies are excluded.

## Near-duplicates

Character 5-gram Jaccard on normalized text. Threshold **0.9**. Candidate pairs are proposed by 128-permutation MinHash / LSH (32 bands × 4 rows, PCG64 seed 20261213, BLAKE2b n-gram hashes) and verified with exact Jaccard.

T009-A-R1 retains MinHash for acquisition screening and adds exhaustive exact 5-gram Jaccard verification across the selected primary and denoising narratives. Violations are corrected with the frozen cluster rule above.

## Cluster rule

- If a near-duplicate cluster contains more than one topic, **exclude the entire cluster**.
- If a cluster is confined to one topic, keep the member with the lexicographically earliest `sha256(normalized_text)` and exclude the rest.

This prevents related templates from crossing topic-grouped partitions without relaxing category balance.

## Length and validity

Non-empty printable text; 40–250 words.

## Flags (not automatic exclusion)

Perspective (first/third/mixed), dialogue markers, identical openings, calmness/relaxation lexical overlap.
