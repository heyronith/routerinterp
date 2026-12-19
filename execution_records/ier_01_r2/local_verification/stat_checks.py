"""IER-01-R2 statistical checks of the corrected projection gate. Synthetic data only; $0, CPU."""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

from routerinterp.representations.t011_r2.analysis import compare_projection_pairs
from routerinterp.representations.t011_r2.metrics import (
    median_per_iteration_global_spearman,
    topic_clustered_bootstrap_projection_spearman,
)

SEED = 20261218
N_BOOT = 2000


def scenario(per_pos, per_neg, noise, seed=0, n_topics=15, n_iter=8, topic_sd=0.5):
    rng = np.random.default_rng(seed)
    topics, cls = [], []
    for t in range(n_topics):
        topics += [f"t{t:02d}"] * (per_pos + per_neg)
        cls += [1] * per_pos + [0] * per_neg
    cls = np.array(cls, float)
    n = cls.size
    topic_eff = np.repeat(rng.normal(0, topic_sd, n_topics), per_pos + per_neg)
    base = cls + topic_eff + rng.normal(0, 0.3, n)
    left = np.stack([base + rng.normal(0, 0.05, n) for _ in range(n_iter)], 1)
    right = left + rng.normal(0, noise, left.shape)
    return left, right, topics


def ref_median(left, right):
    vals = []
    for i in range(left.shape[1]):
        r = spearmanr(left[:, i], right[:, i]).statistic
        if np.isfinite(r):
            vals.append(r)
    return float(np.median(vals)) if vals else None


def ref_bootstrap(left, right, topics, seed, n_boot):
    """Independent re-implementation (scipy Spearman) of the topic-clustered bootstrap."""
    uniq = sorted(set(topics))
    arr = np.asarray(topics)
    idx_by = {t: np.flatnonzero(arr == t) for t in uniq}
    rng = np.random.Generator(np.random.PCG64(seed))
    stats, invalid = [], 0
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[str(t)] for t in pick])
        m = ref_median(left[idx], right[idx])
        if m is None:
            invalid += 1
        else:
            stats.append(m)
    s = np.asarray(stats)
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975)), invalid


out = {"budget_usd": 0.0, "data": "synthetic only; no genuine activations read"}

# 1. Observed statistic and CI vs an independent reference (scipy), incl. former fallback layouts.
ref = {}
for label, (p, q) in {"8_per_topic": (2, 6), "4_per_topic": (2, 2), "2_per_topic_former_fallback": (1, 1)}.items():
    for noise in (0.05, 0.3):
        left, right, topics = scenario(p, q, noise, seed=7)
        r = compare_projection_pairs(left, right, topics=topics, pair_name="sim", seed=SEED, n_bootstrap=N_BOOT)
        b = r["bootstrap"]
        lo, hi, inv = ref_bootstrap(left, right, topics, SEED, N_BOOT)
        ref[f"{label}|noise={noise}"] = {
            "gated_observed": round(b["observed_median"], 6),
            "scipy_reference_observed": round(ref_median(left, right), 6),
            "observed_equal": abs(b["observed_median"] - ref_median(left, right)) < 1e-12,
            "gated_ci95": [round(b["ci95_low"], 6), round(b["ci95_high"], 6)],
            "reference_ci95": [round(lo, 6), round(hi, 6)],
            "ci_equal": abs(b["ci95_low"] - lo) < 1e-12 and abs(b["ci95_high"] - hi) < 1e-12,
            "ci_width": round(b["ci95_high"] - b["ci95_low"], 4),
            "zero_width": b["ci95_high"] == b["ci95_low"],
            "n_valid_replicates": b["n_bootstrap"],
            "fallback_used": r["fallback_used"],
            "decision": r["decision"],
        }
out["1_reference_equivalence"] = ref

# 2. Clustering is real: topic-clustered CI vs naive record-level bootstrap on topic-correlated session noise.
rng = np.random.default_rng(3)
left, right, topics = scenario(2, 6, 0.0, seed=11)
shock = np.repeat(rng.normal(0, 0.35, 15), 8)[:, None]          # topic-level session drift
right = left + shock + rng.normal(0, 0.05, left.shape)
clustered = topic_clustered_bootstrap_projection_spearman(left, right, topics, seed=SEED, n_bootstrap=N_BOOT)
naive = topic_clustered_bootstrap_projection_spearman(left, right, [f"r{i}" for i in range(len(topics))], seed=SEED, n_bootstrap=N_BOOT)
out["2_clustering_effect"] = {
    "topic_clustered_ci_width": round(clustered["ci95_width"], 4),
    "record_level_ci_width": round(naive["ci95_width"], 4),
    "clustered_wider": clustered["ci95_width"] > naive["ci95_width"],
}

# 3. Determinism.
a = topic_clustered_bootstrap_projection_spearman(left, right, topics, seed=SEED, n_bootstrap=200)
b = topic_clustered_bootstrap_projection_spearman(left, right, topics, seed=SEED, n_bootstrap=200)
out["3_deterministic_same_seed"] = a == b

# 4. Undefined correlations.
und = {}
left, right, topics = scenario(2, 6, 0.05, seed=5)
l1 = left.copy(); l1[:, 3] = 1.0                                   # one constant iteration
r1 = compare_projection_pairs(l1, right, topics=topics, pair_name="s", seed=SEED, n_bootstrap=200)
und["one_constant_iteration"] = {
    "per_iteration_3_spearman": r1["per_iteration"]["3"]["spearman"],
    "observed_is_median_of_7_not_8": abs(r1["bootstrap"]["observed_median"] - median_per_iteration_global_spearman(np.delete(l1, 3, 1), np.delete(right, 3, 1))) < 1e-12,
    "decision": r1["decision"],
    "flagged_in_output": any(k for k in r1 if "undefined" in k or "n_iterations_used" in k),
}
l2 = np.ones_like(left)
r2 = compare_projection_pairs(l2, right, topics=topics, pair_name="s", seed=SEED, n_bootstrap=50)
und["all_iterations_constant"] = {"observed": r2["bootstrap"]["observed_median"], "decision": r2["decision"]}
r3 = compare_projection_pairs(left[:2], right[:2], topics=topics[:2], pair_name="s", seed=SEED, n_bootstrap=50)
und["n_records_2"] = {"observed": r3["bootstrap"]["observed_median"], "decision": r3["decision"]}
l4 = left.copy(); l4[:10, :] = np.nan                               # 10 of 120 records non-finite
r4 = compare_projection_pairs(l4, right, topics=topics, pair_name="s", seed=SEED, n_bootstrap=200)
und["nan_in_10_records"] = {
    "observed": round(r4["bootstrap"]["observed_median"], 6),
    "equals_statistic_on_110_finite_records": abs(r4["bootstrap"]["observed_median"] - median_per_iteration_global_spearman(left[10:], right[10:])) < 1e-12,
    "decision": r4["decision"],
    "n_reported": r4["n"],
}
out["4_undefined_correlations"] = und

# 5. Invalid bootstrap replicates (resamples that leave a column constant).
left = np.zeros((120, 8)); topics = [f"t{t:02d}" for t in range(15) for _ in range(8)]
rng = np.random.default_rng(9)
left[:8] = rng.normal(size=(8, 8))                                   # only topic t00 varies
right = left + rng.normal(0, 0.01, left.shape) * (left != 0)
r5 = compare_projection_pairs(left, right, topics=topics, pair_name="s", seed=SEED, n_bootstrap=N_BOOT)
out["5_invalid_replicates"] = {
    "n_bootstrap_requested": r5["bootstrap"]["n_bootstrap_requested"],
    "n_valid_replicates": r5["bootstrap"]["n_bootstrap"],
    "n_invalid_dropped": r5["bootstrap"]["n_bootstrap_requested"] - r5["bootstrap"]["n_bootstrap"],
    "decision_still_issued": r5["decision"],
    "min_valid_replicate_guard": False if r5["decision"] != "inconclusive" else "inconclusive",
}

json.dump(out, sys.stdout, indent=1, default=str)
print()
