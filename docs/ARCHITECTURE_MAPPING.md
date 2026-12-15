# Huginn architecture mapping (T006)

Empirical map under the locked Path-C runtime and pinned Huginn-500B checkpoint.
Machine-readable companion: `execution_records/t006/execution_map.json`.

## Sandwich (verified)

| Block | Physical layers | Count | Runs |
| --- | --- | --- | --- |
| Prelude | 0–7 | 8 | Once |
| Recurrent core | 8–19 | 12 | `loop_times = 8` |
| Coda | 20–27 | 8 | Once |

**Logical layer applications:** \(8 + 12\times8 + 8 = 112\).

## Intervention and measurement sites

| Site | Physical layers | Role |
| --- | --- | --- |
| End-of-core carried state | **19** | Primary intervention site (before next injection) |
| Primary routing window | **8–10** | First three recurrent layers of the following iteration |

## Cross-iteration reachability

Routers in physical layers **8–19** for recurrent iterations **1…7** are
architecturally reachable from the preceding iteration’s carried state (via
injection). Prelude/coda are outside the feedback locus.

**Reachability ≠ demonstrated causal influence.** T006 does not intervene or
estimate affect directions.

## Reinjection (F8)

\(h \leftarrow \exp(-dt\cdot a)\,h + dt\,(W e)\) with \(D=\exp(-dt\cdot a)\).
Linear retention ‖Dδ‖/‖δ‖ is an engineering diagnostic only — not a prediction
of the full nonlinear trajectory.

## Prefix cache

H1 three-layer and H2 full-tail revalidated under Path C at sequence lengths
32 / 128 / 256. Exact agreement required for adoption; otherwise caching stays
disabled.
