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

## 3. Haj Ahmed & Bandarkar (2026) — Router sensitivity in loops

| Field | Value |
| --- | --- |
| Citation | Haj Ahmed & Bandarkar, arXiv:2612.12529 |
| URL | https://arxiv.org/abs/2612.12529 |
| Verification | **Verified** (arXiv abs HTTP 200). |

**Established findings (as used in IPR-01):** In weight-shared loops, size-matched perturbations frequently move downstream routers; motivates specificity controls beyond generic sensitivity.

**Relevance:** Primary competing explanation for H1; calibrates random/control baselines.

**Limitations / untested here:** Does not evaluate affective concept interventions or natural-correspondence to affect-category routing contrasts.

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

## 5. Ye et al. (2026)

| Field | Value |
| --- | --- |
| Citation | Ye et al., arXiv:2604.17837 |
| URL | https://arxiv.org/abs/2604.17837 |
| Verification | **Verified** (arXiv abs HTTP 200). Full text not deep-read in this task. |

**Relevance:** Prior work in the broader MoE / routing / interpretability neighborhood cited by IPR-01 novelty review.

**Limitations / untested here:** Does not, on the project’s reading of the IPR-01 record, close the affect → cross-iteration routing → affect loop question. Exact delta should be tightened when the manuscript cites it.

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

Within the sources verified above, **no work was found that tests whether validated affective representations causally modulate earlier-layer expert routing across recurrent iterations and whether routing-mediated computation alters subsequent affective trajectories** under control-relative, natural-correspondence, and odd/even feedback rules as specified in this repository’s protocol. Closest works address looped MoE design (IFM), emotion concepts (Sofroniew/Sun), generic router sensitivity (Haj Ahmed & Bandarkar), or routing interventions/interpretability (Athmaram, Lasy, Marbut & Wheeler) **without** closing that joint loop.

This statement must be updated if later literature search finds a direct predecessor.
