# IPR-03 scientific failure analysis

Baseline: `f57cfe869e964438476b5b3a8a34d97caba17a60`.

The original P2-F2 gate failure is preserved. This analysis does not
authorize paid execution, T013, or sealed-test access. The dose
amendment is proposed for scientific review and does not rewrite the
production lock.

## P2-F2 diagnosis

BF16 quantization of a 0.25 L2 request on authenticated carried states rotates the realized perturbation below cosine 0.95. Realized/requested ratios remain above 0.95.

Offline BF16 reproduction maximum cosine difference: 5.022903204476847e-10.
Empirical all-prompt floor: 0.58 L2.

## Proposed prospective dose grid

Failed grid: [0.25, 1.125, 2.0].
Proposed grid: [0.6, 1.125, 2.0].
Both 0.95 thresholds are retained. Selection used numerical fidelity only.

## Natural-SD mapping

- desperation_versus_other_affect: discovery SD 10.5597; 0.25 L2 = 0.0237 SD; 0.60 L2 = 0.0568 SD; 2.0 L2 = 0.1894 SD.
- relaxation_versus_other_affect: discovery SD 4.5696; 0.25 L2 = 0.0547 SD; 0.60 L2 = 0.1313 SD; 2.0 L2 = 0.4377 SD.
- relaxation_versus_calmness: discovery SD 5.3094; 0.25 L2 = 0.0471 SD; 0.60 L2 = 0.1130 SD; 2.0 L2 = 0.3767 SD.
Even the retained 2.0 L2 dose remains below the registered 0.25 natural-SD level for these primary directions. That mapping was not used to select the prospective grid.

## Retention

Doses 1.125 and 2.0 can be retained. Dose 0.25 cannot.
Incremental GPU work is one replacement dose: 264 packs / 1056 forwards.

## Natural contrasts

The six discovery contrasts are archived. Length sensitivity now uses
pair total variation distance because signed expert-mass means cancel.

Stop for scientific review.
