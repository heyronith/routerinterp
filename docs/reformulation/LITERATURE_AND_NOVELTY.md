# R001 — Literature and novelty

**Campaign:** Functional State–Routing Feedback  
**Baseline:** `757192b268efcb27b96dabcf5f51b260d2aef567`  
**Expenditure:** `$0.00`  
**Inspection date:** 2026-12-25  

This matrix records primary sources inspected for R001. Evidence labels: **verified** means the cited page or full text was retrieved in this task; **partial** means abstract or secondary characterization only. No source below is treated as having demonstrated the complete proposed mechanism.

The complete proposed mechanism is:

1. a functionally identified threat-appraisal-associated state, distinct from ordinary computational variables
2. causal modulation of earlier-layer expert routing on a later recurrent iteration
3. routing-mediated change in the subsequent trajectory of that state
4. directional feedback under matched controls

**Novelty finding:** no inspected source demonstrates this complete mechanism in a looped MoE. Several sources demonstrate components. Closest overlaps are recorded below. This finding remains contingent on later literature monitoring.

## 1. Functional emotion representations

| Citation | Demonstrated mechanism | Conditions | Limitations | Overlap with proposed mechanism |
| --- | --- | --- | --- | --- |
| Sofroniew, Kauvar, Saunders, Chen et al. *Emotion Concepts and their Function in a Large Language Model*. Transformer Circuits, 2026-04-02; arXiv:2604.07729. Verified. | Linear emotion-concept vectors from synthetic stories; residual-stream probes; steering changes preferences and some misaligned behaviors. Authors call this **functional emotions** and deny any implication of subjective experience. | Claude Sonnet 4.5; 171 emotion words; story averages; neutral-PC projection. | Single model; off-policy synthetic stories; possible dataset confounds; steering mechanism opaque; no routing or recurrence analysis. | Closest functional-emotion precedent. Does not identify a threat-appraisal state or test routing mediation. |
| Zou et al. *Representation Engineering: A Top-Down Approach to AI Transparency*. arXiv:2310.01405. Verified. | Population-level reading and control vectors for high-level concepts, including emotion-related concepts. | Dense LLMs; linear probes and steering. | Steering success is not construct identification; no MoE routing loop. | Methodological parent of later steering work. Insufficient alone for affect association. |
| Turner et al. *Steering Language Models With Activation Engineering*. arXiv:2308.10248. Verified. | ActAdd: contrastive activation addition steers sentiment and related output properties. | Dense models; prompt-pair differences. | Dose and site selected for behavioral effect; no functional identification or routing controls. | Behavioral steering is explicitly insufficient for this campaign. |
| Tak, Banayeeanzade, Bolourani, Kian, Jia, Gratch. *Mechanistic Interpretability of Emotion Inference in Large Language Models*. Findings of ACL 2025, 13090–13120. arXiv:2502.05489. Verified. | Emotion representations localized in mid-layers; appraisal probes for pleasantness, agency and predictability; appraisal steering changes emotion inference. | Autoregressive LLMs including Llama 3.2 1B; emotion-classification prompts. | Studies emotion **inference about text**, not a model's own assigned-objective threat. No MoE routing or cross-loop mediation. | Closest appraisal-theory precedent. Shows appraisal dimensions can be probed and steered. Does not establish the proposed construct in Huginn. |
| Yongsatianchot, Torshizi, Marsella. *Investigating Large Language Models' Perception of Emotion Using Appraisal Theory*. arXiv:2310.04450. Verified. | LLM answers on the SCPQ appraisal instrument resemble some human dynamics but miss key appraisal dimensions such as controllability. | davinci-003, ChatGPT, GPT-4; questionnaire responses. | Behavioral questionnaire study; no internal identification; instruction-sensitive. | Warns that appraisal-like language is not evidence of an internal appraisal state. |
| Sun, Yan, Lu, Lee, Zhang, Shao. *Valence–Arousal Subspace in LLMs: Circular Emotion Geometry and Multi-Behavioral Control*. arXiv:2604.03147. Verified. | Emotion steering vectors organize in a valence–arousal subspace with circular geometry. | Llama and Qwen3; GoEmotions-derived vectors. | Dense representation analysis; no recurrent routing feedback. | Supports discriminant contrasts, not the full mechanism. |

## 2. Causal abstraction and activation interchange

| Citation | Demonstrated mechanism | Conditions | Limitations | Overlap |
| --- | --- | --- | --- | --- |
| Geiger, Lu, Icard, Potts. *Causal Abstractions of Neural Networks*. NeurIPS 2021; Geiger, Ibeling, Zur et al. *Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability*. JMLR 26(83):1–64, 2025; arXiv:2301.04709. Verified. | Interchange interventions test whether a high-level causal model abstracts a network. | Formal causal models and neural interchange. | Abstraction success depends on the alignment and the high-level model. | Supplies the interchange logic for donor-state transfer. |
| Geiger, Wu, Potts, Icard, Goodman. *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations*. CLeaR 2024, PMLR 236:160–187; arXiv:2303.02536. Verified. | Distributed Alignment Search finds linear subspaces for distributed interchange. | Trained nets; gradient-aligned subspaces. | A successful DAS direction can still be an unfaithful attribution. | Motivates low-dimensional interchange, with additional faithfulness checks. |
| Heimersheim and Nanda. *How to use and interpret activation patching*. arXiv:2404.15255. Verified. | Practical rules: exploratory vs confirmatory patching; residual-stream first; path patching for mediation vs amplification; prompt distribution matters. | Transformer circuits. | Patching a component shows involvement in a contrast, not a unique construct. | Directly informs identification and H2 mediation tests. |
| Zhang and Nanda. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*. ICLR 2024; arXiv:2309.16042. Verified. | Prefer in-distribution counterfactual prompts over Gaussian noising; logit difference as a localization metric. | Language-model patching. | Metric and corruption choices can create artifacts. | Supports counterfactual scenario pairs and logit-difference scoring. |
| Makelov, Lange, Nanda. *Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching*. ICLR 2024; arXiv:2311.17030. Verified. Some later listings also include Geiger. | Subspace patching can change outputs by activating a dormant pathway even when the patched subspace is not the faithful feature. | IOI and factual recall. | End-to-end success is not faithfulness. | Requires full-state patching diagnostics, random-subspace controls, and checks beyond output change. |
| Mueller et al. *How Reliable are Causal Probing Interventions?* IJCNLP 2025; arXiv:2408.15510. Verified. | Reliability of causal probing interventions varies by layer and method. | Causal probing. | Probe success is not causal identification. | Probe decodability remains insufficient. |

## 3. Mechanistic interpretability of MoE routing

| Citation | Demonstrated mechanism | Conditions | Limitations | Overlap |
| --- | --- | --- | --- | --- |
| Lasy, Cai, Ayonrinde. *RouterInterp: Understanding Superposed Specialisation in Mixture of Experts Routing*. ICML 2026, PMLR 306; arXiv:2610.11775. Verified. | SAE-based explanations of routing; superposed specialization. | gpt-oss-20b and OLMoE-1B-7B; non-looped. | Name collision with this repository; no affect or recurrence. | Adjacent routing interpretability. Pre-publication rename remains required. |
| Ye et al. *Polysemantic Experts, Monosemantic Paths: Routing as Control in MoEs*. arXiv:2604.17837. Verified. | Residual state splits into a router-visible control signal and an orthogonal content channel. Expert paths, not single experts, are the proposed unit. | Six non-looped MoE architectures. | Does not test recurrent affect feedback. A candidate state could sit in the content channel and leave routing unchanged. | Direct H1 alternative: routing insensitivity can be a localization result, not only a failed pipeline. |
| Athmaram et al. *What MoE Routing Controls: Causal Interventions on Expert Trajectories*. arXiv:2611.22120. Verified. | Router-logit path steering changes format outputs; concept-path steering shifts probabilities with little text change. | Qwen3-30B-A3B; non-looped generation. | Direct router-logit manipulation is a different pathway from representation-driven routing. | Useful as a routing-instrument control, but R001 forbids treating router-logit manipulation alone as the specificity positive control. |
| Haj Ahmed and Bandarkar. *Do Mixture-of-Experts Transformers Repair Routing Errors?* arXiv:2612.12529. Verified. | Misroutes leave slightly more damage than size-matched nulls; freezing downstream routers removes 31–44% of early-misroute damage; random noise of the same size often changes downstream routes. Gate mass moved is more informative than flip rate. | OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite; WikiText-2; non-looped. | Not a looped-MoE result. Transfer to Huginn is an extrapolation. | Motivates size-matched nulls, gate-mass measures, and clamp controls. Does not demonstrate affect-specific routing. |
| Antoine, Béchet, Langlais. *Part-Of-Speech Sensitivity of Routers in Mixture of Experts Models*. COLING 2025; arXiv:2412.16971. Verified. | Routing paths predict POS across six MoE models. | Non-looped MoEs. | Syntactic specialization, not appraisal. | Shows routers track ordinary computational/linguistic variables. |

## 4. Cross-loop expert specialization

| Citation | Demonstrated mechanism | Conditions | Limitations | Overlap |
| --- | --- | --- | --- | --- |
| Huang, Shi, Chen, Wen, Liu, Xing, Ma. *Towards Looped Models Done Right, Part I*. arXiv:2610.23036. Verified. | Huginn sandwich, prelude-conditioned injection, and separately initialized recurrent state. In the Huginn MoE, top-2 expert identities vary across iterations. Forcing iterations 2–8 to reuse iteration-1 expert identities reduces accuracy on ARC-Easy, ARC-Challenge, BoolQ, COPA, PIQA and MMLU, including MMLU −11.2. | From-scratch Huginn and Ouro MoEs; 500B tokens; 25 experts, top-2. | Does not study affective states or representation–routing feedback. Route freezing here is an accuracy intervention, not an appraisal test. | Strongest existing evidence that **iteration-specific expert selection is causally used** in this architecture. That is not evidence that a threat-appraisal state modulates routing. |
| Geiping, McLeish, Goldstein et al. *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. NeurIPS 2025; arXiv:2502.05171. Verified. | Prelude–core–coda recurrence; random state init; input injection each step; latent reasoning without extra tokens. | Huginn-0125, 3.5B dense recurrent-depth model. | Different checkpoint and scale from the locked IFM MoE Huginn. No MoE routing analysis in the cited abstract/design sections. | Architectural ancestor of the locked model. Cross-loop state persistence is possible in principle. |

## 5. Recurrent-state persistence and path independence

| Citation | Demonstrated mechanism | Conditions | Limitations | Overlap |
| --- | --- | --- | --- | --- |
| Anil et al. *Path Independent Equilibrium Models Can Better Exploit Test-Time Computation*. NeurIPS 2022; arXiv:2211.09961. Verified. | Path independence: a recurrent operator converges to the same limiting behavior regardless of current state. | Equilibrium / deep-thinking models. | Path independence can **erase** interventions if later iterations reconverge. | Direct threat to H2/H3: an early routing or state change may be attenuated by later recurrence. |
| Geiping et al., arXiv:2502.05171. Verified. | Input injection plus random initialization are used to promote stable recurrence and path-independent steady states. | Dense Huginn. | IFM Part I found mixed effects of random initialization in its matched LM setting and did not directly measure multi-start path independence. | Locked Huginn uses random hashed init and persistent injection. Later routing experiments must measure immediate post-intervention state and subsequent recurrent states on a comparable basis. |
| Huang et al., arXiv:2610.23036. Verified. | Persistent prelude injection gives every recurrent step a direct path back to the input. | Huginn family. | Injection can restore prompt information after an internal intervention. | H2/H3 must distinguish feedback from input reinjection. |
| Hao et al. *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut). arXiv:2412.06769. Verified. | Last hidden state is fed back as the next input embedding. | Dense LLMs with latent thoughts. | Sequence-length recurrence, not depth recurrence or MoE routing. | Adjacent latent-state persistence, not the proposed mechanism. |
| Dehghani et al. *Universal Transformers*. arXiv:1807.03819. Verified. | Depth-wise recurrence with shared transition. | Sequence models. | No MoE routing. | Historical recurrence baseline. |

## 6. Activation intervention fidelity

| Citation | Demonstrated mechanism | Conditions | Limitations | Overlap |
| --- | --- | --- | --- | --- |
| Zhang and Nanda, arXiv:2309.16042; Heimersheim and Nanda, arXiv:2404.15255. Verified. | OOD corruption and inappropriate metrics produce unreliable patching. | LM patching. | Natural donor interchange is preferred to large arbitrary doses. | Supports naturally occurring donor states rather than the previous campaign's large steering dose. |
| Makelov et al., ICLR 2024. Verified. | Subspace interventions can be unfaithful. | Subspace patching. | Low-dimensional success needs diagnostic full-state patching. | Required in `CAUSAL_IDENTIFICATION.md`. |
| Project record: IPR-03 prospective FAIL numerical at `9e8b4d8`; relative-dose FAIL integrity at `856c121`; T013–T016 fidelity floors cosine and norm ratio ≥ 0.95. Verified in-repo. | Intervention fidelity is an empirical constraint on this runtime. | Locked Huginn Path-C. | Previous campaign met mechanical fidelity after recovery; scientific effects still failed specificity tests. | Reuse existing fidelity and clamp/replay machinery; do not treat mechanical success as construct validity. |

## 7. Representation–routing causal mediation

| Citation | Demonstrated mechanism | Conditions | Limitations | Overlap |
| --- | --- | --- | --- | --- |
| Zhang, Ouyang, Shi, Wang. *RARE: Decoupling Representation Steering from Expert Routing in Mixture-of-Experts Language Models*. arXiv:2608.21236. Verified. | In tested MoEs, routing changes less when response behavior changes under fixed query semantics than when query semantics change. Preserving clean routing recovered steering. RARE projects perturbations into the router null space. | Six open-weight MoEs; harmfulness, truthfulness, factual editing. | Non-looped; steering, not appraisal identification. The result is an alternative to H1: behavior can change along unchanged routes. | Closest representation–routing decoupling result. A later H1 test must beat this alternative with control-relative routing effects. |
| Marbut, Wheeler, Olson. *Decomposing Refusal Steering in Mixture-of-Experts Models*. arXiv:2606.04160. Verified. | Refusal steering works in MoEs; a single expert can recover much of the effect; refusal signals differ from routing behavior. | Three open MoEs. | Safety/refusal, not threat appraisal or recurrence. | Shows representation steering and routing can dissociate. |
| Zhang, Li, Ouyang, Shi, Wang. *Understanding Safety-Sensitive Expert Behavior in Mixture-of-Experts LLMs*. arXiv:2605.29708v1; later revised as RASET, EMNLP 2026. Verified. | Routing is largely topic-driven; safety behavior can change with little routing change. | Aligned MoEs. | Safety setting. | Same dissociation: topic/semantics dominate routing more than some behavioral variables. |
| Project T017 synthesis. Verified in-repo. | Previous desperation intervention changed routing versus baseline, but control-relative H1–H3 tests did not support the previous mechanism. | 24 validation prompts; 12 topics. | Exploratory; four draws per ensemble. | Direct local negative evidence against the previous operationalization. Not evidence that every possible functional state is inert. |

## 8. Complete-mechanism assessment

| Component | Already demonstrated in inspected literature? |
| --- | --- |
| Functional emotion or appraisal representations in some LLMs | Yes, in dense or non-looped settings, with stated limitations |
| Interchange / patching as a causal identification method | Yes, with known illusions |
| MoE routing can be intervened on and can affect outputs | Yes, mostly in non-looped MoEs |
| Iteration-specific expert selection is used by Huginn MoE | Yes, IFM Part I route-reuse intervention |
| Recurrent state persistence and possible path independence | Yes as architectural properties; intervention survival is untested here |
| Representation change with little routing change in MoEs | Yes, RARE / Marbut / Zhang et al. |
| Identified threat-appraisal state, distinct from ordinary computational variables, modulating later-iteration Huginn routing and receiving routing-mediated feedback | **No inspected source demonstrates this** |

The complete proposed mechanism has not been demonstrated. That gap is not evidence that the mechanism exists.

## 9. Implications for R001

- Do not treat Sofroniew-style emotion vectors, probe AUROC, or steering as construct validation.
- Identify the candidate state with counterfactual interchange, not with routing outcomes.
- Use naturally occurring donor states.
- Keep router-logit positive controls as instrument checks only; they do not test the intended cross-loop representation pathway.
- Design H2/H3 to survive or fail against path independence, input reinjection, attention, residual propagation and attenuation.
- If the candidate state cannot be separated from semantic threat, relevance, expected loss, uncertainty, difficulty, lexical form, action selection or urgency, stop.
