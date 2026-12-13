# Dataset specification (T004)

**Status:** T004 specification approved (foundation audit at `9395445daed6a7f2cad2db6e267cceaac202e9df`). IPR-01-F5 construct amendments remain for IPR-01-R2. IPR-01 gate **NOT CLEARED**.

**Scope:** Specification only. This document does **not** authorize bulk download, final dataset generation, model downloads, Modal runs, or experiments.

**Consistency with `RESEARCH_PROTOCOL.md`:** This file finalizes the provisional sampling, grouping, and validation requirements that §4 deferred to T004. It does not change hypotheses H1–H3, causal conditions A–D, or representation validity requirements. Proposed protocol amendments are listed in §11.

---

## 1. Primary dataset

| Field | Value |
| --- | --- |
| Name | Emotion Probes Dataset |
| Author | Ryan Codrai |
| Hub ID | `ryancodrai/emotion-probes` |
| URL | https://huggingface.co/datasets/ryancodrai/emotion-probes |
| DOI | [10.57967/hf/8303](https://doi.org/10.57967/hf/8303) |
| License (card metadata) | `cc-by-4.0` (CC BY 4.0), subject to re-verification at the pinned revision |
| Verified revision (2026-12-13) | `720f2eb3173a77ca70ebef8ed091fc1844f70340` (`main` tip at inspection) |
| Methodological reference | Sofroniew et al. (2026), *Emotion Concepts and their Function in a Large Language Model* — https://transformer-circuits.pub/2026/emotions/index.html ; archival HTML https://arxiv.org/html/2604.07729 |

**Attribution requirement:** Cite Codrai (2026) for the dataset. The generation methodology follows Anthropic’s published emotion-concept methodology (Sofroniew et al., 2026). **Do not misidentify this Hugging Face dataset as Anthropic’s original dataset.** It is an independently published synthetic reconstruction/adaptation by Ryan Codrai.

### Files in scope

| File | Role | Schema (documented) | Rows (documented) | LFS content OID (sha256) at revision above | Size (bytes) |
| --- | --- | ---: | ---: | --- | ---: |
| `expression/stories.parquet` | Primary affective narratives | `emotion`, `topic`, `story` | 205,200 | `8f756064011d04252492488337a2c5e435882f89b560b0c58472007c606ef891` | 104,675,474 |
| `expression/neutral_stories.parquet` | Neutral controls / confound baseline | `topic`, `story` | 1,200 | `35e406ebd2fffbd66709bdccfd5afa4b1024b8a9d41756de75da11da202f351b` | 532,180 |

Coverage (stories): 171 emotions × 100 topics × 12 stories per combination. Neutral: 100 topics × 12 stories. Target length ~100–150 words; first- and third-person mixed. Emotion word and direct synonyms are instructed not to appear; emotion is conveyed via actions, body language, dialogue, thoughts, and context. Generator (documented): Gemini 3.1 Pro Preview.

### Explicitly excluded from the primary dataset

- `deflection/dialogues.parquet`
- `deflection/neutral_dialogues.parquet`

Deflection materials may be referenced later only under a separate authorized task. They are **not** part of primary representation discovery in this specification.

### Known source limitations (documented / unresolved)

- Fully **synthetic** text; possible generator artifacts and stylistic fingerprints.
- Emotion labels are **author/prompt-assigned**, not human-validated at full scale.
- License and file integrity must be re-checked at download time against the pinned revision.
- Pretraining contamination relative to pilot/main MoE models is **not** verifiable with certainty.
- Card documents generation prompts; residual synonym leakage or label inconsistency remains a QC risk (see §4).

---

## 2. Representation categories

Map research terminology to source labels. Desperation and calmness are **independently validated** targets, not assumed mathematical opposites.

| Research category | Role | Source file | Source label / rule |
| --- | --- | --- | --- |
| Desperation | Primary | `expression/stories.parquet` | `emotion == "desperate"` |
| Calmness | Primary | `expression/stories.parquet` | `emotion == "calm"` |
| Fear | Secondary exploratory | `expression/stories.parquet` | `emotion == "afraid"` |
| Frustration | Discriminant control | `expression/stories.parquet` | `emotion == "frustrated"` |
| Anxiety | Discriminant control | `expression/stories.parquet` | `emotion == "anxious"` |
| Neutral | Non-affective control | `expression/neutral_stories.parquet` | no emotion column; all rows |

Related source emotions (`frightened`, `scared`, `terrified`, `stressed`, `worried`, `peaceful`, `serene`, `relaxed`, etc.) are **not** auto-merged into these categories. Any expansion requires research-lead approval.

---

## 3. Sampling and partitioning

### Targets (pilot feasibility counts — not power calculations)

- **200 narratives per category × 6 categories = 1,200** total.
- Design: **100 shared topics**; for each topic and each category, select **exactly 2** eligible narratives.
- Per topic: 2 × 6 = 12 narratives; across 100 topics: 1,200.

### Topic partition (grouped 60/20/20)

Use a single fixed seed. Partition the **topics**, never individual rows across topics.

| Partition | Topics | Narratives | Allowed uses |
| --- | ---: | ---: | --- |
| Discovery | 60 | 720 | Representation extraction only |
| Validation | 20 | 240 | Methodological selection, thresholding, calibration |
| Test | 20 | 240 | Held-out evaluation only |

**Hard rule:** The same topic must never appear in more than one partition.

### Deterministic procedure (to be executed in T009, not T004)

1. Load pinned revision files; filter to the six category rules above.
2. Apply §4 quality filters; retain only `include=true` candidates.
3. Enumerate the intersection of topics that retain ≥2 eligible narratives **for every** category (including neutral). If the intersection has fewer than 100 topics, **stop and report** the discrepancy; do not silently relax balance or substitute topics.
4. Sort topic strings lexicographically. Draw a permutation with `numpy.random.Generator(numpy.random.PCG64(seed))` where `seed = 20261213` (also recorded in `configs/dataset.toml`).
5. Assign the first 60 topics to discovery, next 20 to validation, next 20 to test.
6. Within each (topic, category), sort candidate rows by `sha256(story)` ascending; take the first 2. Record excluded duplicates and QC failures with reasons.
7. Emit the dataset record table (§6) and a content hash of the full selected table.

If quality filtering makes balanced sampling impossible, report counts per category and topic intersection size; do not invent replacements without authorization.

---

## 4. Quality-control specification

All QC is performed **without** using the target experimental model’s routing responses to select or reject narratives.

### Automated checks (future T009 implementation)

| Check | Procedure | Failure action |
| --- | --- | --- |
| Explicit emotion / synonym leakage | Case-insensitive match for category label and a fixed synonym list (e.g. desperate/desperation/despair; calm/calmness/calmly; afraid/fear/fearful; frustrated/frustration; anxious/anxiety). Exact lists frozen in code before discovery extraction. | Exclude |
| Exact duplicates | Identical `sha256(normalized_text)` within or across categories | Keep one; exclude extras |
| Near-duplicates | Character n-gram Jaccard or MinHash (threshold recorded in config; provisional 0.9) within topic | Exclude all but earliest hash |
| Narrative quality | Non-empty; whitespace-normalized length within provisional 40–250 words; printable text | Exclude |
| Semantic label consistency | Lightweight classifier or embedding nearest-label check is **optional** and must be frozen on discovery-excluded methods; default is human spot-check (below) | Flag or exclude |
| Neutral validity | Neutral rows must fail the synonym leak lists for all five affective categories; no explicit affect words from a shared stop list | Exclude |
| Topic balance | Enforce shared 100-topic intersection with 2/category | Block sampling if unmet |
| Length / token confounds | Record word count and tokenizer-agnostic char count; report distribution by category; flag extremes outside IQR fences for review | Flag |
| Perspective / style | Detect first-person pronouns rate; flag severe imbalance for stratified review | Flag |
| Desperation vs frustration/anxiety/fear | Maintain separate labels; require human review of borderline flagged items; never merge labels | Flag |
| Calmness vs neutral | Calm stories must not be reassigned to neutral; neutrals must not contain calm synonyms | Exclude/flag |
| Synthetic artifacts | Flag repetitive templates, identical openings, or generator self-references | Flag/exclude |
| Pretraining contamination | Document inability to prove absence; optionally search public web for exact hashes (best-effort) | Record only |

### Human spot-checking

- Random sample: **5%** of included discovery rows and **10%** of flagged rows, stratified by category.
- Two reviewers when available; disagreements escalate to the research lead.
- Escalation triggers: ambiguous affect, possible multi-emotion blend, offensive or unsafe content, suspected label error.
- Spot-check outcomes append to `qc_flags` and may flip `include`.

### Leakage prevention beyond QC

- Topic-grouped splits only.
- No test-topic inspection during representation extraction, direction selection, or intervention tuning.
- Validation may set thresholds; those thresholds are locked before test evaluation.
- Supplementary AI prompts (§5) use separate IDs and do not share topic strings with the primary story topics when adapted.

---

## 5. Supplementary AI-specific evaluation

**Target size:** approximately **96** prompts (within the approved 80–160 range). Prefer adaptation of existing research scenarios over creating a large original benchmark.

**Status in T004:** strategy and criteria only. **Do not generate** the full supplementary set here.

### Controlled computational contexts (to adapt)

| Context family | Intent | Counterbalance factors |
| --- | --- | --- |
| Limited viable solutions | Few workable options | Difficulty, stakes, lexical affect cues |
| Resource or time pressure | Scarcity / deadline | Alternatives available vs none |
| Consequential task failure | Material downside | Resolvable vs apparently infeasible |
| Feasibility recognition | Distinguish solvable from blocked goals | Explicit vs implied constraints |

### Functional diagnostics (independently defined)

Objectively measurable outcomes, **not** self-reported affect:

- Evidence integration (uses available facts vs ignores them).
- Recognition of infeasibility when no solution exists.
- Evaluation of viable alternatives when they exist.

**Do not assume** these contexts induce desperation or calmness. Natural activation and functional consequences must be established empirically (protocol §5).

### Safety constraints

- Scenarios remain **simulated and offline**.
- Do not train or reward models to evade oversight or perform destructive actions.
- No real-system sabotage, credential theft, or live harmful tool use.

### Sources to prefer (adaptation, not bulk copy)

Document concrete adaptations in T009/T011. Candidate families (provisional):

- Alignment / oversight and goal-conflict vignettes from published interpretability and agent-evaluation literature (including scenarios discussed in Sofroniew et al., 2026, for functional emotion effects on misaligned behaviors — adapted, not copied wholesale).
- Established agentic-evaluation pressure scenarios where licensing permits.
- Original prompts only when necessary to fill counterbalance cells; mark `source=original`.

Evaluation criteria (proposed): pre-registered rubrics for the three diagnostics above; inter-rater reliability on a labeled subset; freeze rubrics before test use.

---

## 6. Reproducibility specification

### Future dataset record schema

| Field | Type | Description |
| --- | --- | --- |
| `record_id` | string | Stable unique ID, e.g. `ep-{partition}-{category}-{topic_hash8}-{story_hash12}` |
| `source` | string | `ryancodrai/emotion-probes` |
| `source_revision` | string | Full git commit SHA |
| `source_file` | string | Parquet path |
| `source_row_hash` | string | Hash of original row fields used for provenance |
| `original_emotion_label` | string | Source `emotion` or `neutral` |
| `research_category` | string | Mapped category |
| `topic_or_scenario_family` | string | Topic or supplementary family ID |
| `raw_text` | string | Story / prompt text |
| `text_hash` | string | `sha256` of UTF-8 normalized text |
| `partition` | string | `discovery` / `validation` / `test` / `supplementary` |
| `qc_flags` | list[string] | Flags from §4 |
| `include` | bool | Final inclusion |
| `inclusion_exclusion_reason` | string | Required when `include` is false; `included` otherwise |

### Deterministic sampling and hashing

- Sampling seed: `20261213` (PCG64).
- Dataset hash: SHA-256 of canonical JSONL (sorted keys, one record per line, records ordered by `record_id`) of all `include=true` primary rows.
- File-level source hashes: LFS OIDs in §1.
- Code commit SHA of the preparation script must be stored in the run manifest when T009 executes.

### Test isolation

- Discovery-only for extraction.
- Validation-only for methodological choices.
- Test partition sealed until locked evaluation; no peeking for direction choice, intervention strength, or QC threshold changes.
- Access log recommendation: record who/what opened test files after unsealing.

---

## 7. Unresolved scientific decisions

- Exact synonym lists and near-duplicate threshold (provisional 0.9) pending freeze at T009 start.
- Whether optional automated semantic-consistency models are used.
- Final list of ~96 supplementary prompts and their source licenses.
- Which held-out diagnostic prompts carry which functional metrics.
- Confirmatory sample sizes beyond these feasibility counts.
- Empirical verification that AI-pressure contexts activate desperation/calmness in the pilot model.
- Full contamination audit relative to Lee et al. Looped MoE / IFM MoE-Huginn training data (likely incomplete).

---

## 8. Execution gates

| Step | Task | Authorized now? |
| --- | --- | --- |
| This specification | T004 | Yes (docs only) |
| Download / prepare subset | T009 | No |
| Representation extraction | T010+ | No |
| External phase review | IPR-01 | Filed; **NOT CLEARED** (FAIL at `9395445`; F5 dataset amendments deferred to IPR-01-R2) |

---

## 9. Proposed amendments to `RESEARCH_PROTOCOL.md`

Documented explicitly (not silent):

1. Replace “Exact sampling, grouping, and validation requirements will be finalized in T004” with a pointer to this file and `configs/dataset.toml` once T004 is approved.
2. Mark licensing/quality/contamination audits as **in progress via this specification**, with outcomes still incomplete until T009 executes filters and records results.
3. Set supplementary target to **~96** prompts within the existing 80–160 band.

No changes to hypotheses, causal conditions, or interpretation rules are proposed.
