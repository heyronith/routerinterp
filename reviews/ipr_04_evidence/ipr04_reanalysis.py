"""$0 independent re-analysis of the archived IPR-03-A exploratory campaign (commit 757192b).

Usage: python -I ipr04_reanalysis.py <git-archive root>
Inputs: six per-invocation raw_measurements.json files, T011 probes, T010 discovery
states, the pinned natural-contrast reference. No sealed-test data. No new forwards.
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

from routerinterp.representations.ipr03_a.natural import load_natural_reference_pattern  # noqa: E402
from routerinterp.representations.ipr03_a.readout import load_desperation_probe_folds  # noqa: E402

REC = ROOT / "execution_records/ipr_03_a/recovery"
rows = []
for f in sorted(glob.glob(str(REC / "IPR-03-A-exploratory-pilot-recovery-gpu_000*/retrieved/*/raw_measurements.json"))):
    d = json.loads(Path(f).read_text())
    for p in d["prompts"]:
        p["_commit"] = d["git_commit_sha"]
        rows.append(p)
topics = sorted({r["topic"] for r in rows})
out = {"n_prompts": len(rows), "n_topics": len(topics),
       "packs_per_prompt": sorted({len(r["packs"]) for r in rows})}
pattern = load_natural_reference_pattern(ROOT)["pattern"]


def tmean(vals):
    """Topic means (ordered) from prompt-level values."""
    g = {}
    for v, r in zip(vals, rows):
        g.setdefault(r["topic"], []).append(float(v))
    return np.array([np.mean(g[t]) for t in topics])


def tci(vals):
    m = tmean(vals)
    se = m.std(ddof=1) / np.sqrt(len(m))
    c = st.t.ppf(0.975, len(m) - 1)
    return {"mean": float(m.mean()), "low": float(m.mean() - c * se), "high": float(m.mean() + c * se)}


def cos(a, b):
    a, b = np.ravel(a), np.ravel(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def packs(r):
    by = {}
    for p in r["packs"]:
        by.setdefault(p["direction"], {})[float(p["sign"])] = p
    return by


def rd(p, x, y):
    return float(p["readout"][x]) - float(p["readout"][y])


TREAT = "desperation_versus_other_affect__iter_0_steering"
fam_of = {p["direction"]: p["family"] for p in rows[0]["packs"]}
controls = [k for k in fam_of if k != TREAT]

# 1. Reproduce registered primary means.
reg = json.loads((ROOT / "execution_records/t017/registered_estimands.json").read_text())
tt = [packs(r)[TREAT][1.0]["tvd_vs_A"]["B"] for r in rows]
bc, da, ca, odd, even = [], [], [], [], []
for r in rows:
    P = packs(r)
    t = P[TREAT]
    bc.append(rd(t[1.0], "B", "C") - np.mean([rd(P[c][1.0], "B", "C") for c in controls]))
    da.append(rd(t[1.0], "D", "A") - np.mean([rd(P[c][1.0], "D", "A") for c in controls]))
    ca.append(rd(t[1.0], "C", "A"))
    mo = lambda d: (rd(P[d][1.0], "B", "C") - rd(P[d][-1.0], "B", "C")) / 2  # noqa: E731
    me = lambda d: (rd(P[d][1.0], "B", "C") + rd(P[d][-1.0], "B", "C")) / 2  # noqa: E731
    odd.append(mo(TREAT) - np.mean([mo(c) for c in controls]))
    even.append(me(TREAT) - np.mean([me(c) for c in controls]))
mine = {"h1_treatment_tvd": tci(tt), "h2_B_minus_C": tci(bc), "h2_D_minus_A": tci(da),
        "h2_C_minus_A_secondary": tci(ca), "h3_odd_control_relative": tci(odd),
        "h3_even_control_relative": tci(even)}
out["reproduction_max_abs_diff_vs_registered"] = max(
    abs(mine[k]["mean"] - reg[k]["primary"]["mean"]) + abs(mine[k]["low"] - reg[k]["primary"]["low"])
    for k in mine)
out["reproduced"] = mine

# 2. Readout scale at iteration 2 and attenuation of the intervention.
files = sorted(glob.glob(str(ROOT / "execution_records/t010_b_r1/artifacts/extraction/primary/ep-discovery-*.json")))
cats = np.array([Path(f).name.split("-")[2] for f in files])


def probe_scores(it):
    folds = load_desperation_probe_folds(ROOT, iteration=it)
    W = np.mean([np.asarray(f["coef"]) / np.asarray(f["standardize_scale"]) for f in folds], 0)
    b = np.mean([f["intercept"] - (np.asarray(f["standardize_mean"]) / np.asarray(f["standardize_scale"]))
                 @ np.asarray(f["coef"]) for f in folds])
    X = np.array([json.loads(Path(f).read_text())["capture"]["iterations"][it]["last_token_values"]
                  for f in files], float)
    return X @ W + b


s2 = probe_scores(2)
sd2 = float(s2.std(ddof=1))
sep2 = float(s2[cats == "desperation"].mean() - s2[cats != "desperation"].mean())
tot = lambda d, sg: [rd(packs(r)[d][sg], "B", "A") for r in rows]  # noqa: E731
t_plus, t_minus = np.array(tot(TREAT, 1.0)), np.array(tot(TREAT, -1.0))
t_odd_total = (t_plus - t_minus) / 2
c_odd_total = np.array([[(rd(packs(r)[c][1.0], "B", "A") - rd(packs(r)[c][-1.0], "B", "A")) / 2
                         for c in controls] for r in rows])
out["readout_iteration2"] = {
    "discovery_logit_sd_in_sample_folds": sd2,
    "desperation_minus_other_logit": sep2,
    "treatment_B_minus_A_plus_k": tci(t_plus),
    "treatment_B_minus_A_minus_k": tci(t_minus),
    "treatment_total_odd_effect_logit": tci(t_odd_total),
    "treatment_total_odd_effect_in_sd": float(t_odd_total.mean() / sd2),
    "treatment_minus_control_mean_total_odd": tci(t_odd_total - c_odd_total.mean(1)),
    "control_total_odd_abs_mean_logit": float(np.abs(c_odd_total).mean()),
    "treatment_C_minus_A_plus_k_in_sd": float(np.mean(ca) / sd2),
    "registered_h3_odd_in_sd": float(mine["h3_odd_control_relative"]["mean"] / sd2),
    "registered_h3_odd_ci_in_sd": [mine["h3_odd_control_relative"]["low"] / sd2,
                                   mine["h3_odd_control_relative"]["high"] / sd2],
    "raw_treatment_B_minus_C_plus_k": tci([rd(packs(r)[TREAT][1.0], "B", "C") for r in rows]),
    "raw_control_mean_B_minus_C_plus_k": tci([np.mean([rd(packs(r)[c][1.0], "B", "C") for c in controls])
                                               for r in rows]),
}


# 3. Draw-aware family contrasts (crossed topics x shared draws).
def crossed(mat):
    """mat: topics x draws of (treatment - draw). Satterthwaite t-interval for the grand mean."""
    T, J = mat.shape
    gm = mat.mean()
    ms_t = J * np.sum((mat.mean(1) - gm) ** 2) / (T - 1)
    ms_d = T * np.sum((mat.mean(0) - gm) ** 2) / (J - 1)
    resid = mat - mat.mean(1, keepdims=True) - mat.mean(0, keepdims=True) + gm
    ms_e = np.sum(resid ** 2) / ((T - 1) * (J - 1))
    var = ms_t / (T * J) + ms_d / (T * J) - ms_e / (T * J)
    var = max(var, ms_e / (T * J))
    comps = [(ms_t / (T * J), T - 1), (ms_d / (T * J), J - 1), (-ms_e / (T * J), (T - 1) * (J - 1))]
    df = var ** 2 / sum(c ** 2 / f for c, f in comps)
    c = st.t.ppf(0.975, max(df, 1.0))
    return {"mean": float(gm), "low": float(gm - c * np.sqrt(var)), "high": float(gm + c * np.sqrt(var)),
            "df": float(df), "topic_only_low": float(gm - st.t.ppf(0.975, T - 1) * mat.mean(1).std(ddof=1) / np.sqrt(T))}


fams = sorted({fam_of[c] for c in controls})
draw_aware = {}
for fam in fams:
    ds = [c for c in controls if fam_of[c] == fam]
    tv = np.column_stack([tmean([packs(r)[TREAT][1.0]["tvd_vs_A"]["B"] - packs(r)[d][1.0]["tvd_vs_A"]["B"]
                                 for r in rows]) for d in ds])
    tc = np.column_stack([tmean([cos(packs(r)[TREAT][1.0]["signed_shift_B_minus_A"], pattern)
                                 - cos(packs(r)[d][1.0]["signed_shift_B_minus_A"], pattern) for r in rows])
                          for d in ds])
    draw_aware[fam] = {"tvd": crossed(tv), "natural_cosine": crossed(tc)}
out["draw_aware_family_contrasts"] = draw_aware

# 4. Natural pattern: odd vs even routing-shift components.
nat = {}
for d in [TREAT] + controls:
    o, e = [], []
    for r in rows:
        sp = np.asarray(packs(r)[d][1.0]["signed_shift_B_minus_A"], float)
        sm = np.asarray(packs(r)[d][-1.0]["signed_shift_B_minus_A"], float)
        o.append(cos((sp - sm) / 2, pattern))
        e.append(cos((sp + sm) / 2, pattern))
    nat[d] = {"odd": float(np.mean(o)), "even": float(np.mean(e)), "odd_prompts": o}
fam_nat = {f: {"mean_odd_cos": float(np.mean([nat[c]["odd"] for c in controls if fam_of[c] == f])),
               "mean_abs_odd_cos": float(np.mean([abs(nat[c]["odd"]) for c in controls if fam_of[c] == f])),
               "mean_even_cos": float(np.mean([nat[c]["even"] for c in controls if fam_of[c] == f]))}
           for f in fams}
ctrl_abs_odd = [abs(nat[c]["odd"]) for c in controls]
out["natural_pattern_odd_even"] = {
    "treatment_odd_cos": tci(nat[TREAT]["odd_prompts"]),
    "treatment_even_cos": nat[TREAT]["even"],
    "families": fam_nat,
    "treatment_abs_odd_rank_among_25": int(1 + sum(a > abs(nat[TREAT]["odd"]) for a in ctrl_abs_odd)),
    "all_controls_mean_even_cos": float(np.mean([nat[c]["even"] for c in controls])),
}

# 5. Both signs for H1 TVD; rank among 25 directions.
both = lambda d: [(packs(r)[d][1.0]["tvd_vs_A"]["B"] + packs(r)[d][-1.0]["tvd_vs_A"]["B"]) / 2 for r in rows]  # noqa: E731
tv_both = {d: tmean(both(d)).mean() for d in [TREAT] + controls}
order = sorted(tv_both, key=lambda k: -tv_both[k])
out["h1_tvd_both_signs"] = {
    "treatment": float(tv_both[TREAT]),
    "treatment_minus_k_only": tci([packs(r)[TREAT][-1.0]["tvd_vs_A"]["B"] for r in rows]),
    "treatment_rank_among_25": order.index(TREAT) + 1,
    "top5": [(k.split("__")[0][:40], round(float(tv_both[k]), 4)) for k in order[:5]],
    "isotropic_mean": float(np.mean([tv_both[c] for c in controls if fam_of[c] == "isotropic"])),
}

# 6. Heterogeneity: generic prompt sensitivity and near-tie routing.
iso_tvd = [np.mean([packs(r)[c][1.0]["tvd_vs_A"]["B"] for c in controls if fam_of[c] == "isotropic"]) for r in rows]
all_tvd = [np.mean([packs(r)[c][1.0]["tvd_vs_A"]["B"] for c in controls]) for r in rows]


def margin(r):
    A = np.asarray(packs(r)[TREAT][1.0]["profiles"]["A"], float)
    s = np.sort(A, axis=1)[:, ::-1]
    return float(np.mean(s[:, 1] - s[:, 2]))


out["heterogeneity"] = {
    "r_treatment_tvd_vs_isotropic_tvd": float(np.corrcoef(tt, iso_tvd)[0, 1]),
    "r_treatment_tvd_vs_all_control_tvd": float(np.corrcoef(tt, all_tvd)[0, 1]),
    "r_treatment_tvd_vs_baseline_2nd_3rd_margin": float(np.corrcoef(tt, [margin(r) for r in rows])[0, 1]),
    "topic_tvd_range": [float(tmean(tt).min()), float(tmean(tt).max())],
    "commits": sorted({r["_commit"][:7] for r in rows}),
}
print(json.dumps(out, indent=1, default=float))
