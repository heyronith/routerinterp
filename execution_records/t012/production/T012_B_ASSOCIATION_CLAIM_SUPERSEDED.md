# T012-B association claim — SUPERSEDED / WITHDRAWN

**Status:** The T012-B positive scientific association claim is **withdrawn**
and **not established**.

## Why

1. The original Modal analyze reported Holm `n_rejected_holm = 0` under the
   retired pseudo-p procedure.
2. The production `REPORT.md` / retrieved `analyze.json` assertion of
   `holm_rejected_any_layer: true` comes from a **post-hoc MULT-01 patch**
   (pseudo_p=0.01) and is not a valid multiplicity result.
3. IER-02 confirmed technical router visibility but found association
   inference not ready (F1–F6).

## What remains valid

- T012-B technical router visibility (120×24 sites, co-verification, non-mock
  extract) stands independently of association results.

## What replaces association analysis

- Exploratory T012-D amendment `T012-D` / baseline `45455d89bbf69eccc61e949a8c04e3d4fd4645b5` defines the
  corrected estimand and inference. Genuine recomputation requires owner
  authorization and remains exploratory / post-result.

Do not overwrite historical `REPORT.md` or retrieved artifacts.
