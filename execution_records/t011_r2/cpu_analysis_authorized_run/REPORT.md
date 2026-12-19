# T011-R2-D-R2 — Authorized Modal CPU analysis (archive)

## Provenance

- Launch commit: `38897068047e0f36d1519cdb5446e1406c842689`
- Extraction execution SHA: `e0dce79d2adc358718cf2c64917d5ea9e448811c`
- Analysis implementation SHA: `38897068047e0f36d1519cdb5446e1406c842689` (dual SHA gate: differ)
- App: `ap-rRozoEszhwKepVBlPBFW3J` (verified stopped)
- Function call: `fc-01MA6JVNS295EYY3H1E5K39TP8`
- `N_BOOTSTRAP`: 2000
- Genuine retrieved Path-C activations: yes (`synthetic=false`)
- Retrieved `analyze.json` SHA-256:
  `4d6181f28b6b48b9b8a6894a18aa5172237db02d59c624a645346aec304ff073`
  (matches remote stage seal)

## Measured expenditure

- App-specific Modal billing (hourly recent object_id): **$0.017622**
- Ledger run_id `T011-R2-D-R2-cpu-analysis` consumed at that amount
- No caller-supplied USD estimate
- Prior failed attempt `ap-tCVxIGt0XEBGrO7SS76tQz` measured **$0.000352**
  (archived separately; reservation released before relaunch)

## Corrections applied after first launch attempt

1. CPU torch pin on Modal image (startup import chain)
2. Nested volume-get artifact dir resolution for hash gate
3. Hourly billing fallback for same-day app object_ids
4. Resume-after-disconnect terminal-call path (no relaunch)

## Stop

`CPU_ANALYSIS_AUTHORIZED` is set **False** after this archive.
**No scientific interpretation. No T012.** Independent scientific audit next.
