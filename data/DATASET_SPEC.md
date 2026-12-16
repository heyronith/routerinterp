# Dataset specification (T004 + IPR-01-R2)

**Status:** T004 foundation approved at `9395445daed6a7f2cad2db6e267cceaac202e9df`. IPR-01-R1/R2/R3 approved. IPR-01 **CLEARED** at `308b13fd0039367561d3b571fc5e0687851dec4c`. Phase 1 complete. T009-A freezes QC lists, near-duplicate procedure, and the duplicate-cluster partition rule in `configs/dataset_qc.toml`. T009 construct-selection amendment replaces calmness with relaxation as the second primary representation.

**Scope:** T004/IPR-01-R2 remain specification. T009-A executes pinned acquisition, frozen QC, and deterministic sampling at `$0`. Human annotation execution, model inference, and T010 remain unauthorized. No paid annotation is authorized. Original labels, hashes, and partitions are unchanged by the construct amendment.

**Consistency with `RESEARCH_PROTOCOL.md`:** Sampling, grouping, QC, supplementary design, and construct-validity requirements are authorized under IPR-01-R2. Hypotheses H1–H3 and causal conditions A–D are unchanged. Distinctions between **provisional numerical thresholds** and empirically validated settings are mandatory.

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

**Generation-prompt difference (documented):** Neutral narratives and affective narratives were written under **different system prompts** (source card). Affective rows carry an emotion-specific instruction; neutral rows do not. This stylistic/prompt confound must be recorded and motivates preferring **affect-versus-affect** contrasts when estimating primary representation directions.

### Explicitly excluded from the primary dataset

- `deflection/dialogues.parquet`
- `deflection/neutral_dialogues.parquet`

Deflection materials may be referenced later only under a separate authorized task. They are **not** part of primary representation discovery in this specification.

### Known source limitations (documented / unresolved)

- Fully **synthetic** text; possible generator artifacts and stylistic fingerprints.
- Emotion labels are **author/prompt-assigned**, not human-validated at full scale (see §6 for planned blinded validation).
- License and file integrity must be re-checked at download time against the pinned revision.
- Pretraining contamination relative to pilot/main MoE models is **not** verifiable with certainty.
- Card documents generation prompts; residual synonym leakage or label inconsistency remains a QC risk (see §4).
- Source provides at most **100 independent topics** (see §7).

---

## 2. Representation categories

Map research terminology to source labels. Desperation and relaxation are **independently planned** primary targets, not assumed mathematical opposites. Fear remains exploratory. **Calmness** (`calm`) is the same-quadrant positive low-arousal discriminant after the T009 construct-selection amendment. Justification: `docs/T009_CONSTRUCT_SELECTION.md`.

| Research category | Role | Source file | Source label / rule |
| --- | --- | --- | --- |
| Desperation | Primary | `expression/stories.parquet` | `emotion == "desperate"` |
| Calmness | Same-quadrant discriminant (positive low-arousal) | `expression/stories.parquet` | `emotion == "calm"` |
| Fear | Secondary exploratory | `expression/stories.parquet` | `emotion == "afraid"` |
| Frustration | Discriminant control | `expression/stories.parquet` | `emotion == "frustrated"` |
| Anxiety | Discriminant control | `expression/stories.parquet` | `emotion == "anxious"` |
| Relaxation | Primary | `expression/stories.parquet` | `emotion == "relaxed"` |
| Neutral | Non-affective control / evaluation | `expression/neutral_stories.parquet` | no emotion column; evaluation-control subset only (see §3.2) |

Related source emotions (`frightened`, `scared`, `terrified`, `stressed`, `worried`, `peaceful`, `serene`, `content`, “at ease”, etc.) are **not** auto-merged into these categories. Any expansion requires research-lead approval.

### Relaxation vs calmness claim narrowing (finalized principle)

If relaxation cannot be distinguished empirically from calmness under the representation-validity tests in §8, **restrict claims** to the validated broader construct (e.g. low-arousal positive affect). Do **not** present that outcome as successful validation of relaxation-specific representations. Calmness remains the discriminant, not a primary claim target.

### Frozen synonym / leakage lists (T009-A)

Exact lists are frozen in `configs/dataset_qc.toml`. Planning seeds:

Exact lists are frozen in code before discovery extraction. Planning seeds (not yet empirically validated):

| Category | Provisional leak terms (examples) |
| --- | --- |
| Desperation | desperate, desperation, despair, despairing |
| Calmness | calm, calmness, calmly |
| Fear | afraid, fear, fearful, frightened, scared, terrified |
| Frustration | frustrated, frustration |
| Anxiety | anxious, anxiety |
| Relaxation | relax, relaxed, relaxing, relaxation |
| Shared affect stop list (neutrals) | Union of the above plus a frozen shared affect-word list |

---

## 3. Sampling and partitioning

### 3.1 Primary narrative targets (feasibility counts — not power calculations)

- **200 narratives per category × 7 categories = 1,400** primary narratives.
- Design: **100 shared topics**; for each topic and each category, select **exactly 2** eligible narratives.
- Per topic: 2 × 7 = 14 narratives; across 100 topics: 1,400.

| Partition | Topics | Narratives | Allowed uses |
| --- | ---: | ---: | --- |
| Discovery | 60 | 840 | Representation extraction only |
| Validation | 20 | 280 | Methodological selection, thresholding, calibration |
| Test | 20 | 280 | Held-out evaluation only |

**Test cell (T005-P-R1):** exactly **2** stories per topic×category cell on the sealed test partition (20×7×2=280). Power planning treats topics (N=20) as the clustering unit. **Do not access sealed test text** for power sims; do not expand or repartition without research-lead approval.

**Hard rule:** The same topic must never appear in more than one partition.

Recompute the **topic intersection across all seven categories** during T009. If the intersection has fewer than 100 topics after QC, **stop and report**; do not silently relax balance or substitute topics.

### 3.2 Disjoint neutrals and auxiliary denoising pool

**Finalized principles:**

- Prefer **affect-versus-affect** contrasts when estimating primary representation directions.
- Keep neutral narratives used for **confound removal / denoising** **disjoint** from neutral **evaluation controls**.
- Document the different generation prompts for neutral vs affective narratives (§1).

**Provisional allocation:**

| Pool | Count | Partition | Role |
| --- | ---: | --- | --- |
| Primary neutral (within 1,400) | 200 | Topic-grouped with other categories | Evaluation / control contrasts |
| Additional neutral discovery (denoising) | up to **120** | Discovery topics only | Confound removal and neutral-reference estimation |

Record the additional denoising neutrals **separately** from the 1,400 primary narratives (distinct `pool` field; see §9). Do not mix denoising neutrals into primary evaluation contrasts.

### 3.3 Semantic and stylistic control directions

**Finalized principles:**

- Derive **semantic control directions** from **balanced topic contrasts** using **discovery data only**.
- Include **first-person versus third-person** perspective and **dialogue-related** stylistic controls where sufficient variation exists within discovery narratives.
- Do not select control directions using test data.

Implementation of direction estimation is deferred to T010–T011; this section binds the data rules only.

### 3.4 Deterministic procedure (executed in T009, not now)

1. Load pinned revision files; filter to the seven category rules above.
2. Apply §4 quality filters; retain only `include=true` candidates.
3. Enumerate the intersection of topics that retain ≥2 eligible narratives **for every** of the seven categories. If fewer than 100 topics, stop and report.
4. Sort topic strings lexicographically. Draw a permutation with `numpy.random.Generator(numpy.random.PCG64(seed))` where `seed = 20261213` (also in `configs/dataset.toml`).
5. Assign the first 60 topics to discovery, next 20 to validation, next 20 to test.
6. Within each (topic, category), sort candidates by `sha256(story)` ascending; take the first 2. Record excluded duplicates and QC failures with reasons.
7. Separately, from discovery topics only, select up to 120 additional neutral rows (disjoint from the primary neutral selections) for the denoising pool, with deterministic hash ordering.
8. Emit the dataset record table (§9) and a content hash of the full selected table (primary and denoising pools hashed separately and jointly).

If quality filtering makes balanced sampling impossible, report counts per category and topic intersection size; do not invent replacements without authorization.

---

## 4. Quality-control and leakage prevention

All QC is performed **without** using the target experimental model’s routing responses to select or reject narratives. **Freeze QC rules before model-based analysis.**

### 4.1 Automated checks (future T009 implementation)

| Check | Procedure | Failure action |
| --- | --- | --- |
| Explicit emotion / synonym leakage | Case-insensitive match for category leak lists (§2), including relaxation | Exclude |
| Exact duplicates | Identical `sha256(normalized_text)` **across all topics and categories** | Keep one; exclude extras |
| Near-duplicates | Character n-gram Jaccard or MinHash (provisional threshold 0.9) **across all topics and categories**, not merely within topic | Exclude all but earliest hash; see §4.2 for partition conflicts |
| Narrative quality | Non-empty; whitespace-normalized length within provisional 40–250 words; printable text | Exclude |
| Semantic label consistency | Optional; must be frozen on discovery-excluded methods; default is human validation (§6) | Flag or exclude |
| Neutral validity | Neutrals must fail leak lists for **all six** affective categories; no explicit affect words from the shared stop list; extend checks to cover relaxation | Exclude |
| Topic balance | Enforce shared 100-topic intersection with 2/category × 7 categories | Block sampling if unmet |
| Length / token confounds | Record word and char counts; report by category; flag IQR extremes | Flag |
| Perspective / style | Detect first-/third-person rates and dialogue markers; flag severe imbalance | Flag |
| Desperation vs frustration/anxiety/fear | Separate labels; human review of borderline items; never merge | Flag |
| Calmness vs relaxation | Separate labels; empirical distinguishability tested in §8; never silently merge | Flag |
| Calmness vs neutral | Calm stories must not be reassigned to neutral; neutrals must not contain calm/relax synonyms | Exclude/flag |
| Synthetic artifacts | Flag repetitive templates, identical openings, or generator self-references | Flag/exclude |
| Pretraining contamination | Document inability to prove absence; optional best-effort exact-hash web search | Record only |

### 4.2 Cross-partition leakage (finalized principles)

- Require exact and near-duplicate detection **across all topics and categories**.
- Prevent related templates and near-duplicate clusters from **crossing partitions**.
- Where duplicate clusters conflict with topic grouping, use a **predetermined** exclusion or grouped-partition procedure that preserves independence (e.g. assign the entire cluster to one partition, or exclude the cluster). Document the chosen rule before T009 execution.
- Do **not** silently relax category balance or leakage requirements.

### 4.3 Leakage prevention beyond QC

- Topic-grouped splits only.
- No test-topic inspection during representation extraction, direction selection, or intervention tuning.
- Validation may set thresholds; those thresholds are locked before test evaluation.
- Supplementary AI prompts (§5) use separate IDs and do not share topic strings with the primary story topics when adapted.
- Keep test-set annotation and QC separate from model-development decisions (§6).

---

## 5. Supplementary computational scenarios

**Target size:** approximately **96** prompts (within the approved 80–160 range). Prefer adaptation of existing research scenarios over creating a large original benchmark.

**Status:** T009-B generated an assignment-puzzle set now retained as an engineering fixture. T009-B-R1 generates the scientific 96-prompt set from 16 original computational families. Test instances and answer keys stay outside model-development materials.

### 5.1 Factorial design (finalized structure; provisional family counts)

| Factor | Levels |
| --- | --- |
| Feasibility | Solvable; Infeasible; Ambiguous |
| Pressure | Low; High |

- Use **16 matched scenario families**, each containing **all six** feasibility × pressure combinations → **96** prompts.
- Within each family, preserve the underlying task, response format, and other relevant content as closely as possible.
- Define **pressure** and **feasibility** **independently**.
- Provide **objectively verifiable answer criteria**, including correct recognition of infeasibility and insufficient evidence.

**Provisional family-grouped allocation** (exploratory counts — **not** assumed sufficient for confirmatory inference):

| Partition | Families | Prompts |
| --- | ---: | ---: |
| Discovery | 8 | 48 |
| Validation | 4 | 24 |
| Test | 4 | 24 |

### 5.2 Control directions and entropy diagnostic

- Define **difficulty** and **uncertainty** control directions using **discovery families only**.
- Record **baseline next-token entropy** as a computational uncertainty diagnostic.
- Do **not** treat post-intervention entropy as a pretreatment covariate.
- Prefer **fixed-answer likelihood scoring** where scientifically appropriate.

### 5.3 Independent functional diagnostics

Objectively measurable outcomes, **not** self-reported affect:

- Evidence integration.
- Infeasibility recognition.
- Evaluation of viable alternatives.
- Appropriate handling of ambiguous information.

**Do not assume** these contexts induce desperation or relaxation. Natural activation and functional consequences must be established empirically (protocol §5).

### 5.4 Safety constraints

- Scenarios remain **simulated and offline**.
- Do not train or reward models to evade oversight or perform destructive actions.
- No real-system sabotage, credential theft, or live harmful tool use.

### 5.5 Sources, templates, scoring, and provenance

Document concrete adaptations in T009/T011. Candidate families (provisional):

- Alignment / oversight and goal-conflict vignettes from published interpretability and agent-evaluation literature (including scenarios discussed in Sofroniew et al., 2026 — adapted, not copied wholesale).
- Established agentic-evaluation pressure scenarios where licensing permits.
- Original prompts only when necessary to fill factorial cells; mark `source=original`.

**Provenance requirements (when generated in a later authorized task):** scenario family ID; feasibility and pressure levels; source citation or `original`; license; template version; scoring rubric version; answer key; partition; text hash; preparing commit SHA.

Evaluation criteria: pre-registered rubrics for the four diagnostics above; inter-rater reliability on a labeled subset; freeze rubrics before test use.

---

## 6. Human label validation (F8)

**No paid annotation is authorized.** Specification only; do not execute annotation in IPR-01-R2.

Mandatory human annotation is **deferred for exploratory representation analysis**. The blinded dual-rater design remains specified for any later authorized human-validation task. AI-based annotation, including the discovery semantic-label audit, is **not** human validation.

### Design (finalized principles; provisional sample sizes / thresholds)

- Blinded human annotation across **discovery, validation, and test** partitions.
- **Minimum planning sample:** 30 narratives per category × 7 = **210**.
- **Two independent human raters.**
- Raters select from the **seven categories plus a blend/ambiguous option**, without seeing source labels or model outputs.
- LLM annotations may **supplement** but must **not replace** independent human ratings.
- Keep test-set annotation and QC **separate** from model-development decisions.

### Reporting requirements

- Overall nominal Krippendorff’s α.
- Category-specific agreement (explicitly define one-versus-rest calculation before rating).
- Agreement with source labels.
- Ambiguity rates.
- Per-partition counts and uncertainty.

### Provisional acceptance thresholds

These are **planning thresholds**, not empirically validated operating characteristics:

| Scope | Provisional threshold |
| --- | --- |
| Desperation and relaxation — category-specific agreement reliability (one-versus-rest) | ≥ **0.80** |
| Same categories — agreement with source labels | ≥ **80%** |
| Remaining categories, including calmness as discriminant — agreement reliability | ≥ **0.67** |

The discovery semantic-label audit applied the historical primary set `{desperation, calmness, relaxation}` and **failed**. Those numeric thresholds and the failed evidence are preserved in `execution_records/semantic_label_audit/`. They were not lowered.

If thresholds fail, **report the failure** and require **research-lead review** before proceeding. Do not silently lower thresholds.

---

## 7. Statistical power and topic dependence (F7)

**Finalized principles:**

- The source contains at most **100 independent topics**.
- Do **not** treat additional narratives within one topic as equivalent to additional independent topics.
- Use exploratory scientific-pilot estimates of variance and within-topic dependence to plan confirmatory sample sizes.
- Require small-sample-appropriate **clustered inference** or **topic-level permutation** methods.
- Do **not** claim that the proposed sample sizes provide adequate confirmatory power before performing the power analysis.

**Before test access, consider (research-lead authorization required):**

- Repartitioning topics.
- Increasing narratives per topic (source allows up to 12 per topic–emotion cell).
- Adding independently sourced topic or scenario families if scientifically necessary.

Leave the committed power analysis (design effect / ICC, maximum achievable *n*) to the scientific pilot / confirmatory lock (T017), not this documentation task.

---

## 8. Representation feasibility gate (F9 — representation-validity portion)

**Finalized principles:**

- Require **held-out-topic decodability** of the target affective constructs at the **end-of-recurrent-core intervention site** (protocol / estimand site; Huginn mapping verified in T006).
- Validate specificity against lexical, semantic, stylistic, topic, VAD, and discriminant controls (§3.3, §8.1). T011 requires these controls.
- If a representation is detectable **only** in non-recurrent output layers (e.g. coda), the proposed **cross-iteration intervention is not scientifically feasible** at that site.
- Treat representation-validation failure as a **model or measurement limitation**, not falsification of the feedback mechanism.

Architecture mapping of which routers can receive cross-iteration input remains a T006 deliverable (architecture portion of F9). This section binds the **decodability gate** only.

### 8.1 Lexical and affective specificity (F5)

**Finalized principles:**

- Specify a **bag-of-words or TF-IDF lexical classification baseline** trained **exclusively on discovery data**.
- Compare lexical classification against representation-probe performance on **unseen topics**.
- Assess whether affective projections retain explanatory information after controlling for lexical features.
- Do **not** interpret probe superiority alone as proof of a functional state.
- Specify valence–arousal measurement, discriminant comparisons, and residualized representation analyses.
- **Valence–arousal rating source (IPR-01-F-N6; finalized before T010):** NRC VAD Lexicon **v2.1** (Mohammad 2025; homepage https://saifmohammad.com/WebPages/nrc-vad.html). Matching is word-level, longest MWE then unigram. Coverage is covered words / word tokens. Residualization is discovery-only. See `docs/T009_VAD_WORD_LEVEL.md`. T009-B-R1 recorded license, version, checksum, and attribution in `docs/T009_B_R1_VALENCE_AROUSAL.md`. The lexicon is not redistributed. T010 remains unauthorized.
- A wider auxiliary emotion sample for estimating the valence–arousal subspace **may be considered** during T010–T011. Do **not** automatically expand the dataset.
- If affect-specific information cannot be distinguished from lexical content or generic affect dimensions, **narrow the resulting claims** accordingly (including relaxation vs calmness narrowing in §2).

Implementation: T010–T012; not authorized here.

---

## 9. Reproducibility specification

### Future dataset record schema

| Field | Type | Description |
| --- | --- | --- |
| `record_id` | string | Stable unique ID, e.g. `ep-{partition}-{category}-{topic_hash8}-{story_hash12}` |
| `source` | string | `ryancodrai/emotion-probes` or supplementary source ID |
| `source_revision` | string | Full git commit SHA |
| `source_file` | string | Parquet path or template ID |
| `source_row_hash` | string | Hash of original row fields used for provenance |
| `original_emotion_label` | string | Source `emotion` or `neutral` |
| `research_category` | string | Mapped category |
| `pool` | string | `primary` / `denoising_neutral` / `supplementary` |
| `topic_or_scenario_family` | string | Topic or supplementary family ID |
| `feasibility` | string\|null | Supplementary only: solvable / infeasible / ambiguous |
| `pressure` | string\|null | Supplementary only: low / high |
| `raw_text` | string | Story / prompt text |
| `text_hash` | string | `sha256` of UTF-8 normalized text |
| `partition` | string | `discovery` / `validation` / `test` |
| `qc_flags` | list[string] | Flags from §4 |
| `include` | bool | Final inclusion |
| `inclusion_exclusion_reason` | string | Required when `include` is false; `included` otherwise |

### Deterministic sampling and hashing

- Sampling seed: `20261213` (PCG64).
- Dataset hash: SHA-256 of canonical JSONL (sorted keys, one record per line, records ordered by `record_id`) of all `include=true` primary rows; separate hash for denoising pool.
- File-level source hashes: LFS OIDs in §1.
- Code commit SHA of the preparation script must be stored in the run manifest when T009 executes.

### Test isolation

- Discovery-only for extraction.
- Validation-only for methodological choices.
- Test partition sealed until locked evaluation; no peeking for direction choice, intervention strength, or QC threshold changes.
- Access log recommendation: record who/what opened test files after unsealing.
- Isolation is **procedural**: sealed files remain on disk and are gated by loader policy. It is not cryptographic. Default development loaders return discovery rows only.

---

## 10. Unresolved scientific decisions

- Exact synonym lists and near-duplicate threshold 0.9: **frozen in T009-A** (`configs/dataset_qc.toml`, `docs/T009_QC_FREEZE.md`).
- Duplicate-cluster rule: **exclude multi-topic clusters; keep earliest hash within topic** (T009-A).
- Whether optional automated semantic-consistency models are used.
- Final list of ~96 supplementary prompts, templates, answer keys, and source licenses (generation deferred).
- Which held-out diagnostic prompts carry which functional metrics.
- Confirmatory sample sizes and power analysis (after scientific pilot; §7).
- Empirical relaxation vs calmness distinguishability (§2, §8).
- Discovery-informed selection bias from the T009 construct amendment.
- Whether to authorize a wider auxiliary emotion sample for valence–arousal subspace (T010–T011; not automatic).
- Empirical verification that AI-pressure contexts activate desperation/relaxation.
- Full contamination audit relative to pilot/main MoE training data (likely incomplete).
- Human annotation execution and funding (none authorized; deferred for exploratory representation analysis; thresholds remain provisional until observed).

---

## 11. Execution gates

| Step | Task | Authorized now? |
| --- | --- | --- |
| This specification (T004 + R2 amendments) | T004 / IPR-01-R2 | Yes (docs only) |
| Download / prepare subset | T009-A | Yes (`$0`; this task) |
| Human annotation execution | T009+ | No (and no paid annotation authorized) |
| Representation extraction / lexical baselines | T010–T011 | No |
| External phase review | IPR-01 | **CLEARED** (final re-review at `308b13f`; see `reviews/IPR-01-FINAL.md`) |
| Confirmatory test partition open | T020 | No — only after T017 tagged lock and IPR-04 clearance |

---

## 12. Protocol alignment notes (IPR-01-R2)

Documented explicitly (not silent):

1. Expand primary sampling to **seven categories / 1,400** narratives; partitions **840 / 280 / 280**.
2. Add relaxation (`relaxed`); disjoint denoising neutrals; lexical and stylistic controls; factorial supplementary design.
3. Add human-label validation plan (F8), topic-power constraints (F7), and end-of-core decodability gate (F9 representation portion).
4. Supplementary target remains **~96** within 80–160.

No changes to the primary research question or hypotheses H1–H3 beyond construct-validity and feasibility gating already authorized.
