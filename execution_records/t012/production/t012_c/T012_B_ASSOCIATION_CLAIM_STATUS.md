# T012-B association claim status (post T012-C)

T012-B production artifacts under `execution_records/t012/production/` are
**preserved immutable**, including `REPORT.md` and the post-hoc patched
`routing_analysis/retrieved/analyze.json`.

## Scientific status after T012-C-STAT-01

- The **original Modal** analyze (`original_modal_analyze/analyze.json`,
  sha256 `4063a5cf…`) reported Holm `n_rejected_holm=0` under the retired
  pseudo-p=0.049 procedure.
- The **retrieved** analyze was post-hoc patched (MULT-01, pseudo_p=0.01) to
  claim Holm rejection / positive association. That patch is **not** a valid
  multiplicity procedure and is retired.
- Corrected positive-association claims require the T012-C corrected analysis
  (genuine bootstrap-p Holm, family size 9) on Modal CPU after owner
  authorization. Prep is complete; **paid execution has not run**.

Technical router visibility from T012-B remains intact and is not negated by
a null or pending association result.
