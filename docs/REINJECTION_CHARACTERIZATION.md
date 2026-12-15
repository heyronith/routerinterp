# F8 reinjection characterization (T006)

Raw numerical evidence: `execution_records/t006/reinjection_characterization.json`.

## Equation

\(h \leftarrow \exp(-dt\cdot a)\,h + dt\,(W e)\) with diagonal retention
\(D=\exp(-dt\cdot a)\), \(dt=\mathrm{softplus}(dt\_bias)\), \(a=\exp(A\_log)\).

Verified numerically under Path-C BF16 with an absolute tolerance that accounts
for BF16 rounding.

## Reported quantities

- Learned injection parameters (`A_log`, `dt_bias`, adapter weights)
- Per-dimension and aggregate statistics of \(D\)
- Carried state before injection; retained and injected contributions; state after
- Retained-to-injected norm ratios across iterations and sequence lengths 32/128/256
- Synthetic perturbation retention \(\|D\delta\|/\|\delta\|\)

## Interpretation boundary

The linear retention diagnostic is **not** a prediction of the complete nonlinear
trajectory after reinjection through subsequent layers.
