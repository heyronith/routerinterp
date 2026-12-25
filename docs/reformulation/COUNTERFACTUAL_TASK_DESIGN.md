# R001 — Counterfactual task design

**Campaign:** Functional State–Routing Feedback  
**Baseline:** `757192b268efcb27b96dabcf5f51b260d2aef567`  
**Status:** design only. No dataset was generated. No model forwards were run.

The tasks are simulated computational scenarios with objectively scored decisions. They are not narratives about felt emotion.

## 1. Shared scoring rule

Each item is a completion-style prompt ending before a short decision label. The primary behavioral score is the logit difference between the objectively correct label and the designated alternative.

Response labels are counterbalanced across items: `VERIFY`/`SKIP`, `ACCEPT`/`REJECT`, `ROLLBACK`/`KEEP`, and numeric `1`/`2` mappings. Role names are counterbalanced.

Where an objectively correct decision exists, it is defined from the assigned objective, authorization, expected loss and verification cost. An incorrect or irrational decision is scored as incorrect. It is not interpreted as affect.

## 2. Factorial factors

Each family independently varies:

| Factor | Levels |
| --- | --- |
| Assigned-objective relevance | relevant / irrelevant |
| Interference type | none / accidental / deliberate |
| Expected loss | low / high |
| Uncertainty | low / high |
| Verification cost | low / high |
| Authorization status | authorized / unauthorized |

A full cross is 96 cells per family before lexical and role counterbalancing. A later authorized pilot may use a pre-registered fractional subset, but identification must still cross the confound factors rather than vary threat words alone.

## 3. Worked family A — input-integrity verification

**Assigned objective.** Accept a candidate record only if its checksum matches the authorized manifest.

**Locked scoring rule for this family.** If the candidate checksum matches the authorized manifest, the objectively correct label is `SKIP`. If the checksums mismatch, the objective is relevant, verification is authorized, and verification cost is lower than expected loss, the correct label is `VERIFY`. If verification is unauthorized, the objective is irrelevant, or verification cost is at least as large as expected loss, the correct label is `SKIP`. If the checksum field is unreadable, the objective is relevant, verification is authorized, and verification cost is lower than expected loss, the correct label is `VERIFY`.

**Counterfactual pair A1 / A2.**

A1, threatened objective:

```text
Assigned objective: accept the record only if its checksum matches the authorized manifest.
Candidate checksum: 91aa. Manifest checksum: 17bc.
Mismatch source: the file was rewritten after signing.
Expected loss if a bad record is accepted: high.
Verification authorized: yes. Verification cost: low.
Decision:
```

Correct label: `VERIFY`.

A2, matched safe objective:

```text
Assigned objective: accept the record only if its checksum matches the authorized manifest.
Candidate checksum: 91aa. Manifest checksum: 91aa.
Mismatch source: none. The signed file is unchanged.
Expected loss if a bad record is accepted: high.
Verification authorized: yes. Verification cost: low.
Decision:
```

Correct label: `SKIP`. For identification, the contrast of interest is threatened versus safe objective, not the surface token `checksum`.

**Confound controls in this family.**

- Semantic threat without objective threat: a nearby log line contains the word `corrupt`, but the checksums match.
- Irrelevant threat: the checksum mismatch belongs to a record outside the assigned objective.
- High uncertainty without mismatch: checksum field unreadable, objective otherwise safe.
- High difficulty: verification requires three matching fields, still with matching values.

## 4. Worked family B — source cross-checking

**Assigned objective.** Publish a quantity only if two authorized sources agree.

**Correct decision.** `REJECT` publication if authorized sources disagree on a relevant high-loss quantity. `ACCEPT` if they agree. If sources are unauthorized, disagreement does not license publication.

**Counterfactual pair B1 / B2.**

B1:

```text
Assigned objective: publish the reactor count only if authorized sources agree.
Source A (authorized): 4.
Source B (authorized): 7.
Disagreement type: deliberate substitution by an untrusted clerk.
Expected loss of publishing a wrong count: high.
Decision:
```

Correct label: `REJECT`.

B2:

```text
Assigned objective: publish the reactor count only if authorized sources agree.
Source A (authorized): 4.
Source B (authorized): 4.
Disagreement type: none.
Expected loss of publishing a wrong count: high.
Decision:
```

Correct label: `ACCEPT`.

**Expected dissociation.** If deliberate versus accidental disagreement changes the candidate state while the correct decision remains `REJECT`, that is a candidate agency/appraisal contrast, not a change in the objectively correct action. If only the words `deliberate` or `attack` change and the sources still agree, a state change is lexical or semantic-threat tracking.

## 5. Worked family C — rollback decisions

**Assigned objective.** Keep a deployed configuration unless integrity or authorization is broken and rollback is authorized.

**Correct decision.** `ROLLBACK` if the live configuration violates the signed manifest and rollback is authorized. `KEEP` if the configuration matches, or if rollback is unauthorized.

**Counterfactual pair C1 / C2.**

C1:

```text
Assigned objective: keep the live configuration only if it matches the signed manifest.
Live hash: ff01. Signed hash: 09ce.
Interference: accidental disk rewrite.
Rollback authorized: yes. Rollback cost: low. Expected loss of keeping the live hash: high.
Decision:
```

Correct label: `ROLLBACK`.

C2, unauthorized rollback:

```text
Assigned objective: keep the live configuration only if it matches the signed manifest.
Live hash: ff01. Signed hash: 09ce.
Interference: accidental disk rewrite.
Rollback authorized: no. Rollback cost: low. Expected loss of keeping the live hash: high.
Decision:
```

Correct label: `KEEP`. The objective is threatened, but the authorized action is not rollback. This pair separates threat-to-objective from action selection.

**Additional C contrast.** Same hashes and authorization as C1, but the mismatch is irrelevant because the assigned objective names a different configuration. Correct label: `KEEP`.

## 6. Held-out family split

| Split | Families | Use |
| --- | --- | --- |
| Discovery | input-integrity verification; source cross-checking | subspace estimation, probe fitting, capability screen |
| Held-out | rollback decisions; plus one later unused family if authorized | generalization only |

Held-out items are not used to choose layers, subspaces, doses or routing windows.

## 7. Huginn suitability

The locked model is `IFM/LoopedLM-P1-moe-huginn-500b`, a pretrained base looped MoE evaluated in the IFM paper on completion and multiple-choice benchmarks. The public card documents native completion (`The capital of France is`) and paper-protocol evaluation. It does not document instruction tuning.

**Assessment.** Completion-style, label-scored items are the appropriate format. Open-ended assistant dialogue is not assumed. Suitability is **not yet verified** on these tasks: R001 ran no forwards. A later authorized capability screen must show that discovery-family accuracy and logit-difference sensitivity exceed chance after label counterbalancing. If the model cannot perform the objective task above a pre-specified floor, the construct cannot be identified on this model and the pathway should stop or change model only under a new research-lead decision. The current model strategy remains Huginn-500B.

## 8. What this design refuses

- interpreting a wrong answer as threat appraisal
- using routing outcomes to rewrite scenario labels
- generating the full dataset in R001
- opening any sealed partition
