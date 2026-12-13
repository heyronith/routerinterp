# Related work (IPR-01-R3 / F11)

**Purpose:** Project record of closest prior art and what remains untested relative to this study’s research question (affective representations → cross-iteration expert routing → representation trajectory in a looped MoE).

**Evidence labels:** **Verified** = title/abstract/page retrieved in this task. **Partial** = abstract or secondary page only. **Reviewer-reported** = cited in IPR-01 reports; not fully re-read here.

Do **not** claim novelty beyond the verified literature. No paper found in this pass tests the full affect → routing → affect loop in a looped MoE; that gap claim remains contingent on the sources below and on ongoing literature monitoring.

---

## 1. IFM — Towards Looped Models Done Right, Part I

| Field | Value |
| --- | --- |
| Citation | Huang et al., *Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design*, arXiv:2610.23036 |
| URL | https://arxiv.org/abs/2610.23036 |
| Code / checkpoints | https://github.com/ifm-ai/xllm-loop ; IFM Hub family |
| Verification | **Verified** (arXiv abstract 2026-12-13). Card title uses “Organization” vs arXiv “Design”. |

**Established findings (from abstract):** Isolates recurrence placement, input injection, and recurrent-state organization; favors Huginn-style prelude–recurrent–coda with input injection; MoE Huginn outperforms Ouro-style designs at matched scale; competitive with deeper feedforward MoE under matched FLOPs.

**Relevance:** Supplies the primary architecture, checkpoints, injection dynamics, and matched control family used by this project.

**Limitations / untested here:** Does not study affective representations, routing-mediated affect feedback, or the A–D affect-specific mediation tests in this protocol.

---

## 2. Sofroniew et al. (2026) — Emotion concepts in an LLM

| Field | Value |
| --- | --- |
| Citation | Sofroniew et al., *Emotion Concepts and their Function in a Large Language Model* |
| URL | https://transformer-circuits.pub/2026/emotions/index.html ; archival https://arxiv.org/html/2604.07729 |
| Verification | **Verified** (landing page HTTP 200). Full long-form not re-read end-to-end in this task. |

**Established findings (project use):** Emotion-concept methodology for labeled stories and functional effects; **no claim of subjective emotion**.

**Relevance:** Methodological parent of the Codrai Emotion Probes dataset and of representation-discovery practice.

**Limitations / untested here:** Not a looped MoE routing-feedback study; does not identify affect-specific cross-iteration expert mediation.

---

## 3. Haj Ahmed & Bandarkar (2026) — Routing errors in standard (non-recurrent) MoEs

| Field | Value |
| --- | --- |
| Citation | Haj Ahmed & Bandarkar, *Do Mixture-of-Experts Transformers Repair Routing Errors?*, arXiv:2612.12529 |
| URL | https://arxiv.org/abs/2612.12529 |
| Verification | **Verified** (full text cited in IPR-01-FINAL; abstract/page previously checked). |

**Established findings (standard non-recurrent MoEs):** The paper studies three **standard, non-looped**, fine-grained MoE LLMs (OLMoE-1B-7B, Qwen1.5-MoE, DeepSeek-V2-Lite; typically 60–64 experts, top-4 to top-8) on short WikiText-2 contexts. Reported results include: size-matched **random noise** changing at least one downstream router in **47–97%** of instances; freezing downstream routers removing **31–44%** of the damage from early random **misroutes** (not from noise); and a recommendation to report gate mass moved against a size-matched null.

**Project inference (not a finding of that paper):** Transfer of those magnitudes or mechanisms to **Huginn** (looped / weight-shared recurrence, 25 experts, top-2) is **this project’s extrapolation**, not an established result about recurrent MoEs. That extrapolation motivates measuring control ensembles **in Huginn itself** and not citing Haj Ahmed & Bandarkar as prior evidence about loops.

**Relevance:** Motivates control-relative H1 and size-matched nulls; supplies useful methodological cautions for MoE routing interventions.

**Limitations / untested here:** Not a looped-MoE study; does not evaluate affective concept interventions or natural-correspondence to affect-category routing contrasts.

**Correction note (IPR-01-F-N1):** Earlier project wording (including parts of the original IPR-01 Section A and a prior RELATED_WORK draft) incorrectly framed these results as loop / weight-shared-loop findings. Section A of `reviews/IPR-01.md` is preserved unchanged; this entry and Section B of that file record the correction.

---

## 4. Athmaram et al. (2026) — MoE routing interventions

| Field | Value |
| --- | --- |
| Citation | Athmaram et al., arXiv:2611.22120 |
| URL | https://arxiv.org/abs/2611.22120 |
| Verification | **Verified** (arXiv abs HTTP 200). |

**Established findings (as used in IPR-01):** Router-logit / format-path interventions can strongly shift MoE outputs; useful template for **positive controls**.

**Relevance:** Engineering and scientific positive-control design for mediation/replay pipelines.

**Limitations / untested here:** Not about affective recurrent feedback in Huginn-style models.

---

## 5. Ye et al. (2026) — Control vs content channels in MoE layers

| Field | Value |
| --- | --- |
| Citation | Ye et al., arXiv:2604.17837 |
| URL | https://arxiv.org/abs/2604.17837 |
| Verification | **Verified** (arXiv abs HTTP 200; abstract-level characterization also in IPR-01-FINAL). |

**Established findings (abstract-level):** Splits each MoE layer’s state into a **control signal** that drives routing and an orthogonal **content channel** the router cannot see.

**Relevance to this project:** Directly bears on H1. A valid affect representation could sit in the content channel and leave routing untouched. Under that alternative, end-of-core decodability with a control-relative H1 null is informative about **where affect is carried**, not automatically a pipeline failure (once the T008 positive control has passed).

**Limitations / untested here:** Does not close the affect → cross-iteration routing → affect loop question in looped MoEs.

---

## 6. Marbut & Wheeler (2026)

| Field | Value |
| --- | --- |
| Citation | Marbut & Wheeler, https://arxiv.org/html/2606.04160 |
| Verification | **Partial** (IPR-01 noted abstract-level reading). Not fully re-read here. |

**Relevance (IPR-01):** MoE refusal / steering can act largely apart from routing — motivates separating attention/direct paths from routing-mediated estimands.

**Limitations / untested here:** Not a looped affective feedback design.

---

## 7. Sun et al. (2026) — Emotion geometry

| Field | Value |
| --- | --- |
| Citation | Sun et al., arXiv:2604.03147 |
| URL | https://arxiv.org/abs/2604.03147 |
| Verification | **Verified** (arXiv abs HTTP 200). |

**Relevance:** Valence–arousal organization of emotion vectors; supports discriminant and residualization analyses in the dataset/construct plan.

**Limitations / untested here:** Does not test recurrent MoE routing feedback.

---

## 8. LoopTitan (2026)

| Field | Value |
| --- | --- |
| Citation | LoopTitan, arXiv:2611.34821 |
| URL | https://arxiv.org/abs/2611.34821 |
| Verification | **Verified** (arXiv abs HTTP 200). |

**Relevance:** Broader looped-model / depth-matched comparison literature; cited regarding non-looped depth-matched controls (e.g. MoE-FF112 family context).

**Limitations / untested here:** Not an affective routing-feedback study.

---

## 9. Lasy et al. (2026) — RouterInterp

| Field | Value |
| --- | --- |
| Citation | Lasy et al., RouterInterp, ICML 2026 proceedings: https://proceedings.mlr.press/v306/lasy26a.html |
| Code collision | https://github.com/ilyalasy/routerinterp (name collision with this repository) |
| Verification | **Verified** (proceedings page HTTP 200). |

**Established findings:** Router interpretability methods/branding in standard MoE settings (per title/venue; full paper not re-summarized here).

**Relevance:** Closest **name collision** and adjacent “router interpretation” branding; scientific delta must be stated carefully in the manuscript.

**Limitations / untested here:** Does not address this project’s looped MoE affective feedback question. **Pre-publication rename** of this project is required (F12).

---

## 10. Dataset source (Codrai)

See `literature/DATASET_SOURCES.md`. Codrai Emotion Probes implements Sofroniew-style synthetic stories; not Anthropic’s original dataset.

---

## Novelty statement (conservative)

Within the sources verified above, **no work was found that tests whether validated affective representations causally modulate earlier-layer expert routing across recurrent iterations and whether routing-mediated computation alters subsequent affective trajectories** under control-relative, natural-correspondence, and odd/even feedback rules as specified in this repository’s protocol. Closest works address looped MoE design (IFM), emotion concepts (Sofroniew/Sun), routing-error dynamics in **standard non-recurrent** MoEs (Haj Ahmed & Bandarkar — not loop studies), control/content channel structure (Ye et al.), or routing interventions/interpretability (Athmaram, Lasy, Marbut & Wheeler) **without** closing that joint loop.

This statement must be updated if later literature search finds a direct predecessor.
