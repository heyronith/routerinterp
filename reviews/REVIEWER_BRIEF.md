# External reviewer brief

This brief is self-contained. An external research agent should be able to review without prior conversation context.

**Mode:** read-only. **Expenditure:** $0. Do not configure compute, download models or datasets, run experiments, or modify the repository.

**Repository:** https://github.com/heyronith/routerinterp

Inspect the **actual repository at the commit SHA specified in the review request**. Include relevant code, configurations, tests, logs, artifacts, and primary literature. Do not rely on summaries in place of repository inspection.

---

## Research motivation

The project investigates **computational top-down affective feedback** in recurrent Mixture-of-Experts (MoE) transformers: whether high-level affective representations can causally affect earlier expert routing on later recurrent iterations, and whether the resulting expert computation then changes the trajectory of those representations, without intermediate token generation.

The project makes **no claims of consciousness or subjective emotional experience**.

## Research question

Can high-level affective representations formed in later layers of a recurrent MoE transformer causally modulate earlier-layer expert routing during subsequent recurrent iterations, and does the resulting computation modify the subsequent trajectory of those representations without intermediate token generation?

## Why recurrent MoEs, and why the router

Recurrent (looped) transformers reuse layers across iterations, so a later-layer representation on iteration *t* can, in principle, influence earlier-layer computation on iteration *t+1* without emitting a token. In an MoE, the **router** is the discrete (or sparsely weighted) allocation of computation to experts. It is therefore the primary mechanistic target: if affective representations change what is computed next, routing is a candidate locus. Residual-stream and expert-output measurements are supporting evidence, not a substitute for routing instrumentation.

---

## Hypotheses

Reproduce from `RESEARCH_PROTOCOL.md`. Evaluate each separately. The complete feedback mechanism requires evidence supporting all three.

- **H1:** Affective representation interventions causally alter subsequent earlier-layer expert routing.
- **H2:** Changes in expert routing mediate subsequent computational effects.
- **H3:** Routing-mediated computation reinforces, suppresses, or stabilizes the original affective representation.

---

## Representations

- **Primary candidates:** desperation and calmness. Treat them as independently validated representations, not necessarily opposite directions.
- **Secondary exploratory:** fear.
- **Controls (non-affective and discriminant):** uncertainty, task difficulty, frustration, anxiety, ordinary semantic concepts, and matched random directions.

A decodable representation alone is insufficient evidence of a functional affective state.

---

## Provisional models

- **Pilot candidate:** Lee et al. Looped MoE.
- **Main candidate:** IFM MoE-Huginn.
- Model specifications and checkpoint compatibility remain subject to verification.
- Frozen pretrained model weights.
- Diagnostic probes and representation extraction permitted.

## Provisional dataset strategy

Source: existing Ryan Codrai Emotion Probes dataset, subject to licensing, quality, and contamination audits.

Provisional sampling (feasibility estimates, not power calculations): desperation 200, calmness 200, fear 200, frustration 200, anxiety 200, neutral 200 (total 1,200). Supplement with 80–160 AI-relevant evaluation prompts adapted from established research where practical. Functional validation uses suitable held-out diagnostic prompts rather than automatically constructing a third dataset. Grouped discovery/validation/test splits, provisionally 60/20/20; prevent topic, template, and near-duplicate leakage. Exact sampling and validation requirements are finalized in T004.

## Budget (as documented; no paid compute currently authorized)

- Documentation and governance tasks: $0.
- Pilot estimate: $15–30.
- Proposed pilot cap: $40.
- Full project estimate: $250–600.
- Scaling requires independent pilot review and explicit user approval.

---

## Core causal experiments (conditions A–D)

For identical input tokens:

- **A. Baseline:** unmodified representation, natural routing.
- **B. Representation intervention:** amplify or suppress the target representation and allow natural routing.
- **C. Route freezing:** apply the same representation intervention while clamping specified subsequent routes to baseline assignments.
- **D. Route replay:** do not intervene directly on the representation; replay the altered routing assignments obtained from condition B.

Specify intervention locations and recurrent windows. Distinguish clamping expert indices from clamping routing weights. Use single-shot interventions for primary feedback experiments. Do not repeatedly inject the representation and interpret forced persistence as natural feedback. Analyze direct representation effects separately from routing-mediated effects.

## Experimental controls

No-op intervention; norm-matched random activation directions; non-affective semantic directions; router-logit perturbation-matched controls; router-visible and router-null-space analysis where applicable; multiple intervention strengths; identical token sequences across causal conditions; input reinjection and attention-mediated alternative mechanisms; dense recurrent and non-recurrent architecture comparisons where feasible.

Do not select representation directions solely because they maximize routing changes.

## Unresolved methodological decisions

See `RESEARCH_PROTOCOL.md` §12. They remain unspecified until authorized later tasks resolve them. Do not treat placeholders as completed science.

---

## Reviewer instructions

1. **Critically review the repository** at the specified commit. Verify relevant primary literature rather than accepting citations or summaries on trust.
2. **Challenge the hypothesis rather than confirm it.** Identify what would falsify H1, H2, and H3 under the protocol’s own interpretation rules.
3. **Assess only work scheduled through the requested phase.** Do not demand completed experiments from later phases. Do judge whether the current phase’s artifacts are adequate for the gate’s focus.
4. Identify the **strongest competing explanation** for any claimed or planned effect (including attention-mediated pathways, input reinjection, lexical confounders, and measurement artifacts).
5. Distinguish **verified evidence** (inspected in the repository or primary literature) from **reported** or **inaccessible** evidence.
6. Classify findings as **Critical**, **Major**, **Minor**, or **Advisory**.
7. Use `reviews/REVIEW_TEMPLATE.md`. Return the completed report to the research team. Cursor records the original report verbatim in GitHub as `reviews/IPR-0N.md`. Do not push, commit, or otherwise modify the repository.
8. Remain **read-only**. Incur **$0** cost. Do not begin implementation tasks. This brief is not itself a completed review.

## Phase gates (for scope)

| Gate | After | Focus |
| --- | --- | --- |
| IPR-01 | T004 | Novelty, methodology, dataset design, and feasibility |
| IPR-02 | T008 | Architecture mapping, instrumentation, and measurement correctness |
| IPR-03 | T012 | Representation validity and confounding variables |
| IPR-04 | T017 | Causal evidence, statistical validity, and scaling justification |
| IPR-05 | T022 | Replication, robustness, and alternative explanations |
| IPR-06 | T026 | Manuscript claims and reproducibility |

Governance details: `reviews/README.md`, `AGENTS.md`, `RESEARCH_PROTOCOL.md` (independent phase review section), `ROADMAP.md`.
