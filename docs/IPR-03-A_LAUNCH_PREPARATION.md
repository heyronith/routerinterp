# T013–T016 — Final launch preparation

**Status:** Launch preparation pending audit. Scientific execution unexecuted.  
**Baseline:** `76e3d62cb28d58294d55d2823162ca24b171c97e`  
**Paid execution:** unauthorized. Do not launch until explicit owner expenditure approval.

This package preserves the registered exploratory design. It does not redesign science, run a standalone calibration campaign, or open the sealed test partition.

## Production input handling

- Path-C packs place tokens on the model device and execute under `torch.inference_mode()`.
- Production tokenization uses the original `bos_no_eos` policy: BOS is present, EOS is not forced.
- Last-story-token readout remains the final token after BOS tokenization.

## Matching and H1

- Control realized-norm matching is verified on actual GPU-realized pre/post tensors, separately for each sign.
- Conditions B and C apply identical treatment perturbations.
- H1 reports topic-level treatment TVD, control-relative TVD versus each matched family, and family natural correspondence.

## Archives, provenance and records

- Each completed prompt pack is written immediately. Interrupted invocations keep partial scientific measurements.
- Production loads authenticated directions from committed hashes and refuses caller-supplied direction payloads.
- Six unique sequential invocation identities share one cumulative campaign ledger.
- Launch binds a clean committed git SHA.
- Historical FAIL integrity remains permanent. The independent reviewer approved a conditional recovery; research leadership subsequently suspended it.

## Execution command

```
PYTHONPATH=src:. python -m routerinterp.representations.ipr03_a.supervise
```

The command authenticates the campaign, writes the six invocation payloads, and refuses paid execution while the locks remain closed.

## Stop

Stop for research-lead audit and explicit owner expenditure approval.
