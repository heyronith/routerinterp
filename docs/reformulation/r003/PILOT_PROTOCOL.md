# R003 — Locked pilot protocol

**Status:** locked, not executed.  
**Instrumentation:** reuse existing capture, causal conditions, clamp,
replay and continuation-NLL scoring. No new execution framework.

## 1. Capture alignment and causal masking

The pinned tokenizer hash is
`e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944`.
CPU checks on the local pinned artifact found:

- every capture-prefix token sequence is a prefix of the full-prompt
  sequence
- appending `STATE_CAPTURE_BOUNDARY` does not retokenize the prefix
- identical prefixes produce identical token sequences
- the pinned config uses `causal_attn_backend=flash`

Existing `capture_end_of_core` requires the last-token index to equal
the sequence end. Capture forwards therefore receive only the capture
prefix plus BOS. The capture token is the last prefix token. Suffix
tokens are absent, so they cannot enter the capture state. The final
`Decision:` token of the full prompt is a behavioral token, not the
capture-time state.

No model weights were loaded and no forwards were run.

## 2. Complete response-sequence scoring

`NERAL`, `VODIN` and `KELP` tokenize into multiple tokens. Concatenating
a label directly onto `Decision:` retokenizes the prompt. Scoring
therefore uses a leading-space continuation after `Decision:` and sums
NLL over the complete continuation sequence. First-token-only scoring
is forbidden. Reuse
`routerinterp.fidelity.scoring.continuation_token_nll` and
`routerinterp.fidelity.hellaswag.score_choice_tokens`.

The prompt instruction is now `Emit exactly one mapped response label.`

## 3. Functional intervention lock

Primary operator: naturally occurring donor interchange of a frozen
discovery subspace.

Predicted directions:

- threatened donor to safe recipient moves the independent
  constraint-evaluation readout toward the threatened class
- safe donor to threatened recipient moves it toward the safe class
- same-condition, random-subspace and confound-specific donors do not
  reproduce that transfer

Acceptance criteria:

- discovery capability accuracy `>= 0.70`
- mean complete-sequence score margin `>= 0.20` nats
- realized interchange cosine `>= 0.95`
- held-out transfer exceeds matched controls by `0.25` discovery-score SD
- intervals that include a threshold are inconclusive

Threatened-to-safe and safe-to-threatened transfers are reported
separately. Full-state patching is diagnostic only.

## 4. Independent affect-association test

Discovery does not use affect items. The frozen test is the mean paired
candidate-score difference on matched affective versus control pairs,
residualized against character length and lexical threat-word count.
Success requires that paired separation to exceed intensity-control and
neutral-risk contrasts by `0.25` discovery-score SD. Failure drops
affect claims. Success is not evidence of subjective experience.

## 5. Cross-loop specificity positive control

The positive control uses the same pathway as the scientific test:
intervention at the capture site, then next-iteration earlier-layer
routing with primary measurement on layers 8–10. Direct router-logit
bias is an engineering check only. The evaluation sample is independent
of the sample used to discover the control contrast.

## 6. Feedback timing

First feedback measurement is the first complete recurrent transition
after the intervention, iteration 1. Iterations 2–7 are persistence
measurements. Iteration 2 is not the first feedback measurement.
