"""$0 CPU: numerical feasibility of a relative (scale-equivariant) dose design.

Dose levels rho are fixed from the calibration-state median norm (non-evaluation data):
rho_k = original_dose_k / median_calibration_norm. Fidelity is evaluated with the
unchanged production P2-F2 thresholds on calibration states (design basis) and,
separately, on the 48 retired evaluation states (diagnostic only).
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from routerinterp.representations.ipr03_r2.bf16_realization import (  # noqa: E402
    match_controls_on_realized_norm,
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import isotropic_controls  # noqa: E402

CAL = ROOT / "execution_records/ipr_03_calibration/production"
PF = ROOT / ("execution_records/ipr_03_prospective/production/IPR-03-prospective-preflight/"
             "retrieved/IPR-03-prospective-preflight")
dj = json.loads((CAL / "retrieved/outputs/policy_evidence/bf16_incumbent/direction.json").read_text())
u = np.asarray(dj.get("direction") or dj.get("vector") or dj["unit_direction"], dtype=np.float64)
u /= np.linalg.norm(u)
cal = [np.asarray(json.loads(Path(f).read_text())["state"], dtype=np.float64)
       for f in sorted(glob.glob(str(CAL / "archived_checkpoints/chunk_carried_bf16_incumbent_*.json")))]
ev = [np.asarray(s["carried_state"], dtype=np.float64)
      for s in json.loads((PF / "carried_states.json").read_text())["states"]]
controls = isotropic_controls(u.shape[0], 32, seed=20261223)
med = float(np.median([np.linalg.norm(s) for s in cal]))
rhos = [d / med for d in (0.6, 1.125, 2.0)]


def fidelity(states, rho):
    tmin, cmin, rmin, fails = 1.0, 1.0, 9.0, 0
    for s in states:
        dose = rho * float(np.linalg.norm(s))
        t = realized_bf16_perturbation(s, u * dose)
        m = match_controls_on_realized_norm(t["realized_norm"], controls, original_state=s)
        cs = [realized_bf16_perturbation(s, c * mc["scale"]) for c, mc in zip(controls, m["controls"])]
        tmin = min(tmin, t["directional_cosine"])
        cmin = min(cmin, min(c["directional_cosine"] for c in cs))
        rmin = min(rmin, t["realized_over_requested"], min(c["realized_over_requested"] for c in cs))
        fails += int(not t["accepted_dose"]) + sum(not c["accepted_dose"] for c in cs)
    return {"min_treatment_cos": tmin, "min_control_cos": cmin, "min_ratio": rmin,
            "n_failed_realizations": fails, "n_realizations": 33 * len(states)}


out = {"median_calibration_norm": med, "rho": rhos,
       "absolute_dose_range_eval_states_at_rho1": [rhos[0] * min(map(np.linalg.norm, ev)),
                                                    rhos[0] * max(map(np.linalg.norm, ev))],
       "design_basis_calibration_states": {f"{r:.5f}": fidelity(cal, r) for r in rhos},
       "diagnostic_retired_evaluation_states": {f"{r:.5f}": fidelity(ev, r) for r in rhos}}
print(json.dumps(out, indent=1, default=float))
