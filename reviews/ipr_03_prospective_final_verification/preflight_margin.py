import glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "src"))
from routerinterp.representations.ipr03_prospective.preflight import evaluate_numerical_preflight
A = ROOT / "execution_records/ipr_03_calibration/production/archived_checkpoints"
P = ROOT / "execution_records/ipr_03_calibration/production/retrieved/outputs/policy_evidence/bf16_incumbent"
dj = json.loads((P / "direction.json").read_text())
u = np.asarray(dj.get("direction") or dj.get("vector") or dj["unit_direction"], dtype=np.float64)
S = [np.asarray(json.loads(Path(f).read_text())["state"], dtype=np.float64)
     for f in sorted(glob.glob(str(A / "chunk_carried_bf16_incumbent_*.json")))]
pf = evaluate_numerical_preflight(carried_states=S, direction=u, record_ids=[str(i) for i in range(len(S))],
                                  doses=(0.6,), require_full_grid=False)
norms = np.array([np.linalg.norm(s) for s in S])
mins = np.array([min(r["directional_cosine"] for r in pf["rows"] if r["prompt_index"] == i) for i in range(len(S))])
slope, icpt = np.polyfit(norms, mins, 1)
thr = (0.95 - icpt) / slope
# scaled-state probe: rescale each state to target norms, find first failing norm
probe = {}
for target in (140, 150, 160, 180, 200, 250):
    pr = evaluate_numerical_preflight(carried_states=[s / np.linalg.norm(s) * target for s in S], direction=u,
                                      record_ids=[str(i) for i in range(len(S))], doses=(0.6,), require_full_grid=False)
    probe[target] = sum(1 for i in range(len(S)) if any(not r["accepted_dose"] for r in pr["rows"] if r["prompt_index"] == i)) / len(S)
failed_norms = [115.15, 81.00, 77.48, 78.28, 100.10, 111.63, 95.16, 134.71]
all_norms = np.concatenate([norms, failed_norms])
mu, sd = np.log(all_norms).mean(), np.log(all_norms).std(ddof=1)
from math import erf, sqrt, log
def p_exceed(t): return 0.5 * (1 - erf((log(t) - mu) / (sd * sqrt(2))))
out = {"r_norm_vs_min_cos": float(np.corrcoef(norms, mins)[0, 1]), "max_norm": float(norms.max()),
       "min_cos_at_max_norm": float(mins[norms.argmax()]), "linear_threshold_norm": float(thr),
       "fraction_failing_when_rescaled_to_norm": probe}
for t in (thr, 135.0, 140.0):
    p = p_exceed(t); out[f"P_any_of_48_exceeds_{t:.1f}"] = 1 - (1 - p) ** 48
print(json.dumps(out, indent=1))
# combined estimate: integrate per-prompt failure fraction over the lognormal norm distribution
grid = sorted(probe)
p_prompt = 0.0
for lo, hi in zip(grid, grid[1:] + [1e9]):
    p_prompt += (p_exceed(lo) - p_exceed(hi)) * probe[lo]
print(json.dumps({"per_prompt_fail_prob": p_prompt, "P_any_of_48_fail": 1 - (1 - p_prompt) ** 48}))
