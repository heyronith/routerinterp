"""IER-02 synthetic calibration of the T012-C primary inference. $0, CPU, synthetic only.

Design mirrors T012-C pair construction: 15 topics x 8 records (4 categories x 2) x 7 source
iterations t (840 rows), topic-clustered tie-aware Spearman with percentile bootstrap p
(the repository's own `topic_clustered_tie_aware_inference`).
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

from routerinterp.representations.t011_r2.metrics import spearman_rho
from routerinterp.representations.t012.inference import topic_clustered_tie_aware_inference

N_TOPICS, PER_TOPIC, N_T = 15, 8, 7
CATS = ("desperation", "relaxation", "calmness", "frustration")
B = 500            # bootstrap replicates per simulated test (size estimation only)
N_PERM = 500


def generate(seed, trend=0.0, topic_link=0.0, offcontrast_signal=0.0):
    rng = np.random.default_rng(seed)
    n_rec = N_TOPICS * PER_TOPIC
    topic = np.repeat(np.arange(N_TOPICS), PER_TOPIC)
    cat = np.array([CATS[(i % PER_TOPIC) // 2] for i in range(n_rec)])
    ux, uy = rng.normal(0, 0.5, N_TOPICS), rng.normal(0, 0.5, N_TOPICS)
    uy = np.sqrt(1 - topic_link**2) * uy + topic_link * ux if topic_link else uy
    vx, vy = rng.normal(0, 1.0, n_rec), rng.normal(0, 1.0, n_rec)
    t = np.arange(N_T)

    def ar(n):
        e = np.zeros((n, N_T))
        e[:, 0] = rng.normal(0, 0.5, n)
        for k in range(1, N_T):
            e[:, k] = 0.7 * e[:, k - 1] + rng.normal(0, 0.5 * np.sqrt(1 - 0.49), n)
        return e

    X = trend * t[None, :] + ux[topic][:, None] + vx[:, None] + ar(n_rec)
    Y = trend * t[None, :] + uy[topic][:, None] + vy[:, None] + ar(n_rec)
    if offcontrast_signal:
        off = np.isin(cat, ("desperation", "frustration"))
        Y[off] += offcontrast_signal * X[off]
    return X, Y, topic, cat


def rows(X, Y, topic, mask=None):
    m = np.ones(X.shape[0], bool) if mask is None else mask
    x = X[m].reshape(-1)
    y = Y[m].reshape(-1)
    tp = [f"t{v:02d}" for v in np.repeat(topic[m], N_T)]
    return x, y, tp


def row_shuffle_within_topic(x, tp, rng):
    """T012-C negative control: shuffle rows within topic (breaks t alignment)."""
    s = x.copy()
    tpa = np.asarray(tp)
    for k in set(tp):
        idx = np.flatnonzero(tpa == k)
        s[idx] = s[rng.permutation(idx)]
    return s


def trajectory_permutation_p(X, Y, topic, rng, mask=None):
    """Matched null: permute whole X trajectories among records within topic (t kept aligned)."""
    m = np.ones(X.shape[0], bool) if mask is None else mask
    Xm, Ym, tm = X[m], Y[m], topic[m]
    obs = spearman_rho(Xm.reshape(-1), Ym.reshape(-1))
    groups = [np.flatnonzero(tm == k) for k in np.unique(tm)]
    hits = 0
    for _ in range(N_PERM):
        perm = np.arange(Xm.shape[0])
        for g in groups:
            perm[g] = rng.permutation(g)
        r = spearman_rho(Xm[perm].reshape(-1), Ym.reshape(-1))
        hits += abs(r) >= abs(obs) - 1e-12
    return obs, (1 + hits) / (1 + N_PERM)


def one(args):
    scen, seed = args
    kw = SCEN[scen]["gen"]
    X, Y, topic, cat = generate(seed, **kw)
    rng = np.random.default_rng(seed + 1)
    out = {}
    mask = np.isin(cat, ("relaxation", "calmness")) if SCEN[scen].get("masked") else None
    x, y, tp = rows(X, Y, topic)
    inf = topic_clustered_tie_aware_inference(x, y, tp, n_bootstrap=B, seed=seed)
    out["t012c_reject"] = inf["bootstrap_p"] <= 0.05
    out["t012c_observed"] = inf["observed"]
    if SCEN[scen].get("shuffle"):
        sh = topic_clustered_tie_aware_inference(row_shuffle_within_topic(x, tp, rng), y, tp, n_bootstrap=B, seed=seed + 7)
        out["row_shuffle_control_reject"] = sh["bootstrap_p"] <= 0.05
    if SCEN[scen].get("perm"):
        _, p = trajectory_permutation_p(X, Y, topic, rng)
        out["trajectory_perm_reject"] = p <= 0.05
    if mask is not None:
        xm, ym, tpm = rows(X, Y, topic, mask)
        infm = topic_clustered_tie_aware_inference(xm, ym, tpm, n_bootstrap=B, seed=seed + 3)
        out["masked_reject"] = infm["bootstrap_p"] <= 0.05
    return scen, out


SCEN = {
    "S1_pure_null": {"gen": {}, "n": 300, "perm": True, "shuffle": True},
    "S2_depth_confound_null_within_t": {"gen": {"trend": 0.15}, "n": 200, "perm": True, "shuffle": True},
    "S3_topic_confound_null_within_topic": {"gen": {"topic_link": 0.8}, "n": 200, "perm": True},
    "S4_signal_only_off_contrast_records": {"gen": {"offcontrast_signal": 0.6}, "n": 200, "masked": True},
}

if __name__ == "__main__":
    t0 = time.time()
    jobs = [(s, 1000 * i + j) for i, s in enumerate(SCEN) for j in range(SCEN[s]["n"])]
    agg = {s: {} for s in SCEN}
    with Pool(2) as pool:
        for scen, out in pool.imap_unordered(one, jobs, chunksize=4):
            for k, v in out.items():
                if isinstance(v, (bool, np.bool_)):
                    agg[scen].setdefault(k, []).append(bool(v))
                elif v is not None:
                    agg[scen].setdefault(k, []).append(float(v))
    res = {"design": {"n_topics": N_TOPICS, "records_per_topic": PER_TOPIC, "n_t": N_T, "rows": N_TOPICS * PER_TOPIC * N_T,
                      "bootstrap_B_per_test": B, "n_permutations": N_PERM, "alpha": 0.05,
                      "inference": "routerinterp.representations.t012.inference.topic_clustered_tie_aware_inference @45455d8"}}
    for s, d in agg.items():
        n = SCEN[s]["n"]
        r = {"n_sims": n}
        for k, v in d.items():
            if k.endswith("reject"):
                p = float(np.mean(v))
                r[k + "_rate"] = round(p, 4)
                r[k + "_mc_se"] = round(float(np.sqrt(p * (1 - p) / n)), 4)
            else:
                r[k + "_median"] = round(float(np.median(v)), 4)
        res[s] = r
    res["runtime_s"] = round(time.time() - t0, 1)
    json.dump(res, sys.stdout, indent=1)
    print()
