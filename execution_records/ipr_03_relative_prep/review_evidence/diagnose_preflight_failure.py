"""$0 CPU diagnosis of the IPR-03 prospective numerical-preflight failure (commit cc0a880).

Usage: python -I diagnose_preflight_failure.py <repo_root>
Reads only archived condition-A carried states, the frozen direction and the
archived calibration states. No routing outcomes exist or are computed.
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from routerinterp.representations.ipr03_prospective.preflight import (  # noqa: E402
    evaluate_numerical_preflight,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (  # noqa: E402
    match_controls_on_realized_norm,
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import (  # noqa: E402
    isotropic_controls,
)

PF = ROOT / (
    "execution_records/ipr_03_prospective/production/IPR-03-prospective-preflight/"
    "retrieved/IPR-03-prospective-preflight"
)
CAL = ROOT / "execution_records/ipr_03_calibration/production"
SEED = 20261223
out = {}

dj = json.loads(
    (CAL / "retrieved/outputs/policy_evidence/bf16_incumbent/direction.json").read_text()
)
u = np.asarray(
    dj.get("direction") or dj.get("vector") or dj["unit_direction"], dtype=np.float64
)
u /= np.linalg.norm(u)
D = u.shape[0]
eval_states = [
    np.asarray(s["carried_state"], dtype=np.float64)
    for s in json.loads((PF / "carried_states.json").read_text())["states"]
]
cal_states = [
    np.asarray(json.loads(Path(f).read_text())["state"], dtype=np.float64)
    for f in sorted(glob.glob(str(CAL / "archived_checkpoints/chunk_carried_bf16_incumbent_*.json")))
]
x = eval_states[0]  # failing prompt (norm 150.45)


def ulp(v):
    b = torch.as_tensor(v, dtype=torch.float32).to(torch.bfloat16).float().numpy().astype(np.float64)
    e = np.floor(np.log2(np.maximum(np.abs(b), 1e-30)))
    return np.where(np.abs(b) > 0, 2.0 ** (e - 7), 2.0 ** -133)


# 1. Exact reproduction of the archived failure with production code.
pf = evaluate_numerical_preflight(
    carried_states=[x], direction=u, record_ids=["p0"], require_full_grid=False
)
fails = [r for r in pf["rows"] if not r["accepted_dose"]]
arch = [
    r for r in json.loads((PF / "preflight_archive.json").read_text())["rows"]
    if r["prompt_index"] == 0 and not r["accepted_dose"]
]
out["reproduction"] = {
    "n_failures": len(fails),
    "archived_failures": len(arch),
    "max_abs_cosine_diff": max(
        abs(a["directional_cosine"] - b["directional_cosine"]) for a, b in zip(fails, arch)
    ),
}

# 2. Mechanism on the failing state.
U = ulp(x)
controls = isotropic_controls(D, 32, seed=SEED)
tr = realized_bf16_perturbation(x, u * 0.6)
m = match_controls_on_realized_norm(tr["realized_norm"], controls, original_state=x)
scales = [c["scale"] for c in m["controls"]]


def quant_profile(delta):
    r = np.abs(delta) / U
    return {
        "frac_coords_below_half_ulp": float(np.mean(r < 0.5)),
        "median_abs_delta_over_ulp": float(np.median(r)),
        "energy_frac_in_coords_below_half_ulp": float(np.sum(delta[r < 0.5] ** 2) / np.sum(delta ** 2)),
    }


def pr(v):
    w = v ** 2 / np.sum(v ** 2)
    return float(1.0 / np.sum(w ** 2))


top = np.argsort(-np.abs(x))[: D // 10]
noise_floor = float(np.sqrt(np.sum(U ** 2) / 12.0))
out["mechanism_failing_state"] = {
    "state_norm": float(np.linalg.norm(x)),
    "state_rms_coord": float(np.linalg.norm(x) / np.sqrt(D)),
    "state_kurtosis": float(np.mean((x - x.mean()) ** 4) / np.var(x) ** 2),
    "state_energy_top1pct_coords": float(np.sum(np.sort(x ** 2)[::-1][: D // 100]) / np.sum(x ** 2)),
    "bf16_rounding_noise_floor_norm": noise_floor,
    "dose_0p6_over_noise_floor": 0.6 / noise_floor,
    "relative_dose_0p6": 0.6 / float(np.linalg.norm(x)),
    "treatment_participation_ratio": pr(u),
    "isotropic_participation_ratio_mean": float(np.mean([pr(c) for c in controls])),
    "treatment_energy_share_top_decile_abs_x": float(np.sum(u[top] ** 2)),
    "isotropic_energy_share_top_decile_abs_x": 0.1,
    "treatment_quant_profile_0p6": quant_profile(u * 0.6),
    "control_quant_profile_0p6_mean": {
        k: float(np.mean([quant_profile(c * s)[k] for c, s in zip(controls, scales)]))
        for k in ("frac_coords_below_half_ulp", "median_abs_delta_over_ulp",
                  "energy_frac_in_coords_below_half_ulp")
    },
}

# 3. Scale-free law: min isotropic-control cosine vs relative dose (all 64 states).
pts = []
for s in eval_states + cal_states:
    pfs = evaluate_numerical_preflight(carried_states=[s], direction=u, record_ids=["s"],
                                       doses=(0.6,), require_full_grid=False)
    c = min(r["directional_cosine"] for r in pfs["rows"] if r["kind"] != "treatment")
    t = min(r["directional_cosine"] for r in pfs["rows"] if r["kind"] == "treatment")
    pts.append((0.6 / np.linalg.norm(s), c, t, 0.6 / float(np.sqrt(np.sum(ulp(s) ** 2) / 12))))
pts = np.array(pts)
out["relative_dose_law_64_states"] = {
    "r_relative_dose_vs_min_control_cos": float(np.corrcoef(pts[:, 0], pts[:, 1])[0, 1]),
    "r_dose_over_noise_floor_vs_min_control_cos": float(np.corrcoef(pts[:, 3], pts[:, 1])[0, 1]),
    "min_control_cos_range": [float(pts[:, 1].min()), float(pts[:, 1].max())],
    "min_treatment_cos_range": [float(pts[:, 2].min()), float(pts[:, 2].max())],
    "treatment_minus_control_cos_min_gap": float(np.min(pts[:, 2] - pts[:, 1])),
    "dose_over_noise_floor_range": [float(pts[:, 3].min()), float(pts[:, 3].max())],
}

# 4. Treatment-control quantization asymmetry where everything passed (1.125 and 2.0).
asym = {}
for dose in (0.6, 1.125, 2.0):
    gaps = []
    for s in eval_states:
        pfs = evaluate_numerical_preflight(carried_states=[s], direction=u, record_ids=["s"],
                                           doses=(dose,), require_full_grid=False)
        t = [r["directional_cosine"] for r in pfs["rows"] if r["kind"] == "treatment"][0]
        c = np.mean([r["directional_cosine"] for r in pfs["rows"] if r["kind"] != "treatment"])
        gaps.append(t - c)
    asym[str(dose)] = {"mean_treatment_minus_mean_control_cos": float(np.mean(gaps)),
                       "frac_prompts_treatment_higher": float(np.mean(np.array(gaps) > 0))}
out["treatment_control_quantization_asymmetry_48_eval_states"] = asym


# 5. Candidate QA1: lattice-exact (rounded) controls. Anisotropy of realized controls.
def realized_vec(s, d):
    return np.asarray(realized_bf16_perturbation(s, d)["realized_vector"])


def anisotropy(s, dose):
    Us = ulp(s)
    topk = np.argsort(-np.abs(s))[: D // 10]
    cs = isotropic_controls(D, 32, seed=SEED)
    shares, corr = [], []
    for c in cs:
        r = realized_vec(s, c * dose)
        shares.append(float(np.sum(r[topk] ** 2) / np.sum(r ** 2)))
        corr.append(float(np.corrcoef(r ** 2, Us)[0, 1]))
    t = realized_vec(s, u * dose)
    return {"realized_control_energy_share_top_decile": float(np.mean(shares)),
            "realized_treatment_energy_share_top_decile": float(np.sum(t[topk] ** 2) / np.sum(t ** 2)),
            "requested_isotropic_share": 0.1,
            "corr_realized_control_energy_vs_ulp": float(np.mean(corr))}


out["QA1_lattice_exact_controls_anisotropy"] = {
    "failing_state_0p6": anisotropy(x, 0.6),
    "failing_state_2p0": anisotropy(x, 2.0),
    "calibration_states_0p6_mean_share": float(np.mean(
        [anisotropy(s, 0.6)["realized_control_energy_share_top_decile"] for s in cal_states])),
}


# 6. Candidate QA2: sign-flip (profile-matched) controls of the treatment.
def signflip_controls(n, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return [u * rng.choice([-1.0, 1.0], size=D) for _ in range(n)]


def qa2(states, dose):
    mins, projs = [], []
    sf = signflip_controls(32, SEED)
    for s in states:
        t = realized_bf16_perturbation(s, u * dose)
        mm = match_controls_on_realized_norm(t["realized_norm"], sf, original_state=s)
        cos = [realized_bf16_perturbation(s, c / np.linalg.norm(c) * mc["scale"])["directional_cosine"]
               for c, mc in zip(sf, mm["controls"])]
        mins.append(min(cos))
    projs = [abs(float(np.dot(c, u))) for c in sf]
    return {"min_control_cos": float(min(mins)), "n_states_any_below_0p95": int(sum(v < 0.95 for v in mins)),
            "mean_abs_projection_on_treatment": float(np.mean(projs))}


out["QA2_signflip_controls"] = {
    "calibration_states_0p6": qa2(cal_states, 0.6),
    "diagnostic_only_failing_state_0p6": qa2([x], 0.6),
}
print(json.dumps(out, indent=1))
