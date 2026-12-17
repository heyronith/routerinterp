# T010-R8 pretrained smoke execution

**Baseline:** `cae56dce60ebb18e4cdf1051fbfcaf474dd0ae63`  
**Authorization/implementation commit / execution commit:** `a8f3ec134993f7e1104d62fe6eef14ed0c619eae`  
**Run ID:** `T010-R8-pretrained-extraction-smoke`  
**Attempt ID:** `a3b9fc6821884416a8c82d45c6566fc0`  
**Outcome:** One pretrained L40S smoke run extracted six discovery narratives. Scientific acceptance criteria were met. No automatic retry.

## Authorization and ledger

A fresh R8 authorization row was registered without resetting historical consumes. Before launch, the original T010 consume of `$0.8055676`, the T010-R2 consume of `$0.8055676`, the T010-R4 consume of `$0.8055676`, and the T010-R6 consume of `$0.8055676` remained present. Prior cumulative ledger consume was `$3.2222704`.

The researcher authorized this smoke and treated the budget as a planning estimate, not a strict cutoff. The original `$1` smoke envelope remained in force. The cumulative planning ceiling was `$5` so the authorized smoke could launch after the prior `$4` ceiling had already consumed `$3.2222704`.

Non-compute preflight passed on a clean tree at `a8f3ec134993f7e1104d62fe6eef14ed0c619eae`, including live fixture artifact round-trip and checksum match. Authorization for `T010-R8-pretrained-extraction-smoke` was consumed at `$0.8055676`. Cumulative ledger consume is `$4.027838`, within the `$5` planning budget. Historical consumes were preserved. The ledger was not reset.

## Retrieval and submission

Fixture artifacts were uploaded to `t010/attempts/a3b9fc6821884416a8c82d45c6566fc0/retrieval_fixture`, downloaded, and checksum-verified. Retrieval did not execute a GPU job.

Detached app `ap-bIb9FmZq3y5MKWjlzVe02J` was created. The independent monitor acknowledged that app ID. Function call `fc-01MA0ZX5VFWAPNBCP4V42QJVC2` was spawned. The remote payload records pretrained Path-C extraction on CUDA with BF16 weights from `/models/moe_huginn/500b`. Checkpoint identity `checkpoint_0119210`, hub revision `f1321d5272a11348d5093ad7ab1d310eb9de2e11`, and manifest SHA-256 `9737e9164c83537845fc809a1f5217655f7587e3e0c29b632c77ff02dc33b421` were verified before capture. Locked Path C switched attention to exclusive SDPA FLASH and RMSNorm affine parameters to BF16. NRC VAD status is `verified`. Tokenizer policy is BOS without EOS.

## Artifacts and scientific acceptance

Independent `verify_extraction_output` on the retrieved artifacts passed. Manifest checksums matched. Activations were finite. Capture geometry was aligned.

| Criterion | Result |
| --- | --- |
| Pinned Huginn checkpoint | Verified on the actual pretrained artifact |
| Locked Path C, BF16 | Path C locked; dtype BF16; torch `2.6.0+cu124`; L40S |
| Six discovery narratives, eight recurrences, 48 vectors of dimension 1536 | Extracted. Records: `6`. Vectors: `48`. Dimension: `1536` |
| Capture-site and pre-reinjection alignment | End-of-core carried state before input reinjection at physical layer 19; pre-reinjection aligned |
| Finite activations and checksums | Finite activations; artifact SHA-256 values recorded and independently rechecked |
| Independent reproduction of at least one narrative | Matched for `ep-discovery-anxiety-11ddec92-014925bd0109` across eight last-token hashes |
| Throughput, peak GPU memory, runtime, storage, expenditure | `1012` tokens; extraction elapsed `27.830` s; `36.363` tokens/s; peak GPU memory `16.754` GiB; artifact storage `727605` bytes. Lifecycle wall time `79.319` s. Ledger consume `$0.8055676` |
| Modal application termination | Verified `STOPPED` for `ap-bIb9FmZq3y5MKWjlzVe02J` |

Smoke sample IDs:

- `ep-discovery-desperation-11ddec92-0c6f837bacf8`
- `ep-discovery-relaxation-11ddec92-1109482ac003`
- `ep-discovery-calmness-11ddec92-03c3ccdaea2f`
- `ep-discovery-anxiety-11ddec92-014925bd0109`
- `ep-discovery-neutral-11ddec92-506e85b33302`
- `ep-discovery-neutral-11ddec92-54cda25decba`

Configured pinned image ID remains `im-9L567yuhHDNcr53kiOtBEC`. Runtime logs show overlay images built by attaching current source to the existing image. Volume listing after termination shows `extraction/remote_payload.json`, `extraction/primary`, and `extraction/denoising_neutral`.

## Termination, monitor, billing

Independent `modal app info` reports app `ap-bIb9FmZq3y5MKWjlzVe02J` stopped, with function `t010_extraction_orchestrator` on one L40S. Lifecycle termination verification is `STOPPED` with matching app ID. The independent monitor stopped after verified termination. Historical R6 app `ap-kyhW5hqIvsQQmbOKYSwY43` and R7 CPU app `ap-AYa487KslVJdxXvUff5qlC` remain `STOPPED`.

Immediate Modal billing at job completion listed only CPU `$0.00000985` and Memory `$0.00000167`, totaling `$0.00001152`. That incomplete figure is not the GPU cost. A later billing recheck reports R8 platform billing `$0.02709309`, including L40S `$0.01957917`, CPU `$0.00373284`, Memory `$0.00377976`, and Network Egress `$0.00000132`. Ledger consume is not platform billing. Historical T010 app billing remains unavailable. R4 platform billing remains `$0.02364569`. R6 platform billing remains `$0.02273997`. R7 CPU later billing remains `$0.00094989`.

## Restrictions honored

No automatic retry. Full extraction remains disabled. Sealed test narratives were not opened. Direction estimation and T011 were not started. Historical T010 through T010-R7 evidence trees were not rewritten.

## Status

Stop for independent audit.
