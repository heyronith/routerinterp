"""Lexical-control ensemble check on synthetic data without TF-IDF score ties."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from routerinterp.representations.ipr03_r1.lexical_controls import build_lexical_control_ensemble
from routerinterp.representations.t011_r1.linear import unit_difference_of_means
rng = np.random.default_rng(0)
cats = ["desperation", "relaxation", "calmness", "frustration", "anxiety", "fear"]
import itertools, string
_alpha = ["".join(p) for p in itertools.product(string.ascii_lowercase, repeat=3)]
vocab = {c: [c[:3] + a for a in _alpha[ci*30:(ci+1)*30]] for ci, c in enumerate(cats)}
common = _alpha[1000:1300]
texts, labels, feats = [], [], []
for ci, c in enumerate(cats):
    for i in range(40):
        words = list(rng.choice(common, 60)) + list(rng.choice(vocab[c], 6))
        texts.append(" ".join(words))
        labels.append(1 if c in {"desperation", "relaxation"} else 0)
        v = rng.normal(size=64); v[ci] += 2.0
        feats.append(v)
feats = np.array(feats); labels = np.array(labels)
lex = build_lexical_control_ensemble(features=feats, texts=texts, labels=labels, n_directions=32)
D = np.array([d["direction"] for d in lex["directions"]])
off = (D @ D.T)[~np.eye(32, dtype=bool)]
cls = unit_difference_of_means(feats, labels)
print(json.dumps({
    "n": int(D.shape[0]),
    "pairwise_cosine_min": round(float(off.min()), 3),
    "pairwise_cosine_median": round(float(np.median(off)), 3),
    "cosine_with_class_direction_min": round(float((D @ cls).min()), 3),
    "cosine_with_class_direction_median": round(float(np.median(D @ cls)), 3),
}, indent=1))
from routerinterp.representations.ipr03_r1 import lexical_controls as L
d1 = L._tfidf_score_direction(feats, texts, labels, seed=1)
d2 = L._tfidf_score_direction(feats, texts, labels, seed=2)
print("tfidf-split direction identical across seeds:", bool(np.allclose(d1, d2)), "| norm:", float(np.linalg.norm(d1)))
print("unit_difference_of_means norm on class labels:", float(np.linalg.norm(unit_difference_of_means(feats, labels))))
