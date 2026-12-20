import itertools, string, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from routerinterp.representations.ipr03_r2.residual_direction import nested_residualized_direction
from routerinterp.representations.ipr03_r1.residual_direction import residualize_features_tfidf_pcs
from routerinterp.representations.t011_r1.nested import shared_outer_folds
rng = np.random.default_rng(0)
alpha = ["".join(p) for p in itertools.product(string.ascii_lowercase, repeat=4)][:5000]
texts, topics, feats, lab = [], [], [], []
for ci, c in enumerate(["desperation", "frustration"]):
    for i in range(120):
        texts.append(" ".join(rng.choice(alpha, 150))); topics.append(f"topic_{i % 60}")
        v = rng.normal(size=1536); v[ci] += 0.5; feats.append(v); lab.append(1 - ci)
feats = np.array(feats); lab = np.array(lab)
folds = shared_outer_folds(topics)
t = time.time(); residualize_features_tfidf_pcs(feats, texts, folds[0][0], folds[0][1], n_pcs=8)
print("one_fold_residualization_s", round(time.time() - t, 2), flush=True)
t = time.time(); nested_residualized_direction(features=feats, labels=lab, topics=topics, texts=texts, n_bootstrap=32)
print("perm_refit_s_n240", round(time.time() - t, 2), flush=True)
