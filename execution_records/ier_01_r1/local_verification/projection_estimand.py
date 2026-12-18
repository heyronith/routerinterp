"""IER-01-R1: does compare_projection_pairs bootstrap the frozen projection statistic? ($0, CPU)"""
import json
import numpy as np
from routerinterp.representations.t011_r2.analysis import compare_projection_pairs
from routerinterp.representations.t011_r2.metrics import spearman_rho

def scenario(per_topic_pos, per_topic_neg, session_noise, seed=0, n_topics=15, n_iter=8):
    rng = np.random.default_rng(seed)
    topics, cls = [], []
    for t in range(n_topics):
        topics += [f"t{t}"] * (per_topic_pos + per_topic_neg)
        cls += [1] * per_topic_pos + [0] * per_topic_neg
    cls = np.array(cls, float); n = len(cls)
    topic_eff = np.repeat(rng.normal(0, 0.5, n_topics), per_topic_pos + per_topic_neg)
    base = 1.0 * cls + topic_eff + rng.normal(0, 0.3, n)           # projection onto a contrast direction
    left = np.stack([base + rng.normal(0, 0.05, n) for _ in range(n_iter)], 1)
    right = left + rng.normal(0, session_noise, left.shape)          # second session = first + reproducibility noise
    return left, right, topics

out = {}
for label, (p, q) in {"8_per_topic (desperation/relaxation vs other)": (2, 6),
                      "4_per_topic (relaxation vs calmness)": (2, 2),
                      "2_per_topic (any mask with <3 per topic -> fallback)": (1, 1)}.items():
    for noise in (0.05, 0.15, 0.3):
        left, right, topics = scenario(p, q, noise)
        r = compare_projection_pairs(left, right, topics=topics, pair_name="sim", seed=20261217, n_bootstrap=2000)
        glob = [spearman_rho(left[:, i], right[:, i]) for i in range(8)]
        b = r["bootstrap"]
        out[f"{label} | session_noise={noise}"] = {
            "global_spearman_median_over_iterations (reported per_iteration, not gated)": round(float(np.median(glob)), 4),
            "gated_observed_median": round(b["observed_median"], 4),
            "gated_ci95": [round(b["ci95_low"], 4), round(b["ci95_high"], 4)],
            "n_topics_reported": b["n_topics"], "decision": r["decision"]}
print(json.dumps(out, indent=1))
