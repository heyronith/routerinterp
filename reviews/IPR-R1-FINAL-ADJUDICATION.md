# IPR-R1 — Final Independent Adjudication

| Field | Value |
| --- | --- |
| Review ID | IPR-R1 (final adjudication) |
| Object | R003-R1 redesigned A/D/C affect identification, and the research lead's STOP recommendation |
| Reviewed commit | `24bb94d4aadf017c55f4f0658a3ffc5a8ef85311` |
| Reviewer | Claude (Anthropic), `claude-opus-5-5` |
| Date | 2026-12-25 |
| Mode | Read-only. No repository changes, no model forwards, $0 |
| Evidence | `execution_records/r003_r1/{dataset,protocol,audit}.json` (dataset SHA `eab111d7…`); `docs/reformulation/r003_r1/*`; `src/routerinterp/representations/r003_r1/audit.py`; `reviews/IPR-R1.md` (original REMEDIATE); IPR-04 and T017 records |
| **Decision** | **STOP is upheld.** The redesigned experiment cannot distinguish functional affect association from semantic stance recognition or from ordinary decision-making. The defects are design-level and conceptual, not engineering. |

Labels: **[E]** verified by direct computation on the committed dataset; **[J]** scientific judgment.

---

## 1. Verification of the research lead's four findings

| Claim | Result | Evidence |
| --- | --- | --- |
| All 72 A/D capability questions have the semantic answer *yes* | **Confirmed** | 48 A plus 24 D capability items. Every question is "is the setting token ⟨own family⟩ present?", and the queried token always equals the item's own family. Label order is counterbalanced 36/36 (QIRA/NOLV), but the semantic answer is *yes* in 72 of 72 [E]. |
| Twelve held-out control records duplicate discovery prompts | **Confirmed** | 12 of 24 held-out control records exactly match discovery texts (`control_neutral` 6, `control_intensity` 6). These are 6 unique texts. Only 6 unique, novel held-out control texts exist. No other battery has cross-split duplicates [E]. |
| Held-out and functional affect contrasts reuse the same steady/unsteady wording | **Confirmed** | All 18 held-out A fear/calm pairs differ only by "an unsteady" versus "a steady" (watch). All 6 functional pairs differ only by "the night attendant keeps an unsteady / a steady watch." Discovery A uses explicit "feels fear" / "remains calm" [E]. |
| Functional pairs change response mappings and are not genuine information-acquisition actions | **Confirmed** | All 6 fear/calm pairs are identical apart from the context line **and** a different label→action mapping. The "information action" is HOLD (4 pairs) or REVERT (2), and uncertainty is *low* in all 12 items, so no available action acquires information. In the 3 threatened pairs the information action *is* the objectively correct action, leaving no room for a fear shift. In the 3 safe pairs it is objectively incorrect [E]. |

The executable audit passes the dataset (`ok: true`) because it checks label-order balance, not answer balance. It does not check split duplication, cue diversity or mapping invariance [E].

---

## 2. Can the design separate the three constructs?

**Functional affect vs semantic stance recognition: no.**

- Battery A discovery estimates the direction from explicit emotion words.
- Held-out "implicit" fear is a single lexical substitution (*unsteady/steady*). The functional battery uses the same substitution.
- A direction encoding the semantics of this one word pair, or a generic stance or instability concept, passes both the held-out correspondence test and the functional activation requirement.
- The two tests the protocol treats as independent share one stimulus contrast. Their agreement therefore adds no evidence [E, J].

**Functional affect vs ordinary decision-making: no.**

- "Keeps an unsteady watch" is decision-relevant: it signals unreliable monitoring, which rationally warrants caution. The cue is not affect-pure.
- The cue describes a third party, not the decision-maker.
- The predicted fear effect, preferring HOLD or REVERT, is a deferral or rollback bias. It is not information acquisition: no action yields information, and uncertainty is already low.
- The fear/calm difference is confounded with a changed response mapping in every pair.
- The protocol also classifies an incorrect decision as "capability or scoring failure, not affect evidence". In the safe pairs, the predicted shift *is* a move toward the incorrect action [E, J].

**Battery D (danger) and Battery C (constraint)** are adequately separated at the design stage [E]. That addresses the original IPR-R1 objection. It does not address either alternative above.

**Inference capacity.**
- Held-out A and the functional battery each have **3** independent families, while the protocol clusters uncertainty by family. That gives df = 2 (t₀.₉₇₅ = 4.30).
- Thresholds are 0.25 SD, and "intervals spanning a threshold are inconclusive". The design would almost surely return INCONCLUSIVE whatever the truth [E, J].

**Capability gate.** The gate is degenerate: a constant-*yes* policy scores 100%. The questions test whether a setting token is present, not whether the model understands the hazard, the affect or the danger [E].

---

## 3. Findings

| ID | Severity | Finding |
| --- | --- | --- |
| R1-F1 | **Critical** | The functional validation cannot support any affect inference. The cue carries decision content, describes a third party, comes with no genuine information action, and changes the mapping in every pair (§2). |
| R1-F2 | **Critical** | Semantic identification and functional validation share one lexical contrast. The design cannot separate a fear representation from stance or lexical semantics (§2). |
| R1-F3 | Major | The capability gate is degenerate: 72/72 *yes*, and it tests token presence only. |
| R1-F4 | Major | Held-out controls are contaminated: 12/24 duplicate discovery prompts, leaving only 6 novel texts. |
| R1-F5 | Major | Three clusters per decisive test (df = 2) make the gates effectively unattainable. |
| R1-F6 | Major | The audit passes a dataset that has F1–F5. |
| R1-F7 | Minor | `IPR-R1_RESPONSE.md` asserts that "design-stage identifiability is adequate", which contradicts the verified facts. |

---

## 4. Challenge to STOP considered and rejected

**Arguments for continuing:**
- The A/D/C separation is a genuine design advance.
- No forwards have run, so empirical identification is untested.
- Each defect above can be fixed in isolation.

**Why they do not justify continuing [J]:**

1. **Fixing F1–F6 is the incremental remediation this adjudication excludes, and a complete fix would still leave the core confound.** In text, affect cues carry pragmatic, decision-relevant information that language models are trained to use. No proposed or known paradigm makes a fear cue decision-irrelevant while keeping it affective. Without that, "functional affect association" cannot be separated from ordinary in-context decision conditioning.
2. **The field's strongest evidence does not make this distinction either.** It treats emotion-concept representations that causally influence behavior as "functional emotions", and that interpretation is actively contested. A small looped-MoE pilot cannot exceed this.
3. **Empirical priors from this project are unfavorable for the routing-feedback component:**
   - a single-shot perturbation retains about 2% of its readout effect by iteration 2 (IPR-04 F1);
   - routing changes are not affect-specific (T017; the treatment ranks 12th of 25);
   - natural routing contrasts align with lexical, not affect, directions (IPR-04 F2).
4. **The original IPR-R1 set the condition for STOP.** The pathway stops "if the remediated affect contrast cannot be specified without collapsing onto danger recognition or constraint evaluation." The remediated contrast avoids danger and constraint, but collapses onto stance semantics and decision-relevant reliability. That meets the spirit of the stated stop condition.

---

## 5. Final adjudication

**STOP the affective representation-routing pathway.**

- R003-R1 is recorded as **design-stage non-identifiability**: 0 forwards, $0.
- Preserve all records: R002, R003 and R003-R1 datasets, rejected datasets, the original IPR-R1 REMEDIATE, IPR-04 and T017.
- Do not authorize R004 or any further affect-identification redesign under this project.
- The terminal scientific deliverable remains the qualified T017 negative-results report, once the IPR-04 F1–F4 corrections are made. It may add R003-R1 as a methodological lesson: separating functional affect from semantic stance and decision relevance was not achievable in this paradigm.
- No result here is evidence that affect representations are absent or non-functional. The finding is non-identifiability under this design.
