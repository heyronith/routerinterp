# Path-C prefix-cache revalidation (T006)

Raw evidence: `execution_records/t006/prefix_cache_revalidation.json`.

## Protocol

- Locked Path C (BF16, kernel-param RMSNorm, exclusive SDPA FLASH, B=1)
- H1 three-layer and H2 full-tail at `completed_recurrences=4`
- Representative natural-text inputs at sequence lengths **32 / 128 / 256**
- Exact agreement required for adoption (hidden states, expert identities and
  normalized weights, logits, recurrent init, input encoding)

## Result

**Exact agreement achieved on all lengths and both kinds.** Prefix-cache
optimization is **adopted** under the locked numerical policy.
Intervention batching remains disabled.

Throughput and peak GPU memory are recorded in the JSON evidence
(`throughput` entries; peak ≈ 18.0 GiB on L40S for this campaign).
