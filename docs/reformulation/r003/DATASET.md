# R003 — Locked dataset

**Generator:** `r003_protocol_lock_v1`  
**Dataset SHA-256:** `9dfeeed01cf7f5cbf4ff3853a869696c96e204d625f3605f35dd608f4a1ca725`  
**File SHA-256:** `83938d4403aa430d7124f0b5b80986065bf94c5d55d57559c84dfe8e317f876d`  
**Items:** 240 (120 discovery, 90 held-out, 30 affect)  
**Decision records:** 210  
**Unique computational capture prefixes:** 133  
**Forwards:** 0

Reproduce:

```bash
PYTHONPATH=src:. python -m routerinterp.representations.r003
```

The rejected R002 dataset and the R002-R1 dataset are preserved
unchanged. Computational prefixes are unchanged from R002-R1. Decision
prompts now ask for one mapped response label rather than one response
token. Affect prompts contain no category identifiers.

Capture analysis uses unique prefixes. Behavioral testing retains all
210 decision records, including policy variants.
