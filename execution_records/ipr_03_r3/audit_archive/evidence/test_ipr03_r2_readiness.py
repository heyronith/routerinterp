"""Executable acceptance tests for IPR-03-R2 production readiness (independent audit).

CPU-only. No Modal, no network, no repository writes (all outputs under tmp_path).
Run from the repository root:

    PYTHONPATH=src:. pytest -q -p no:cacheprovider tests/test_ipr03_r2_readiness.py

At commit 40458798 every test in this file is expected to FAIL. Each test encodes one
production requirement traced to an IPR-03 acceptance criterion; it should pass only when
the requirement is genuinely implemented.
"""

from __future__ import annotations

import ast
import itertools
import json
import string
import types
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
import routerinterp.representations.ipr03_r2.authorization as auth
import routerinterp.representations.ipr03_r2.cpu_worker as cpu_worker
import routerinterp.representations.ipr03_r2.gpu_worker as gpu_worker
from routerinterp.representations.ipr03_r1 import spec as r1spec
from routerinterp.representations.ipr03_r1.contrasts import contrast_mask
from routerinterp.representations.ipr03_r1.fn2_lock import build_fn2_lock, write_fn2_lock
from routerinterp.representations.ipr03_r1.lexical_controls import build_lexical_control_ensemble
from routerinterp.representations.ipr03_r2.fn2_ops import (
    enforce_fn2_lock,
    pattern_specificity_metrics,
)
from routerinterp.representations.t011_r1.linear import unit_difference_of_means

ROOT = Path(__file__).resolve().parents[1]
CATS = ["desperation", "relaxation", "calmness", "frustration", "anxiety", "fear", "neutral"]
_ALPHA = ["".join(p) for p in itertools.product(string.ascii_lowercase, repeat=4)][:3000]


def _payload(tmp_path: Path, *, n_per: int = 8, dim: int = 24, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    recs, texts, topics, feats = [], [], [], []
    for ci, c in enumerate(CATS):
        for i in range(n_per):
            t = f"topic_{i % 4}"
            recs.append({"record_id": f"{c}-{i}", "research_category": c, "topic": t,
                         "partition": "discovery", "session": "discovery"})
            texts.append(" ".join(rng.choice(_ALPHA, 40)))
            topics.append(t)
            v = rng.normal(size=dim)
            v[ci] += 1.5
            feats.append(v)
    f = np.asarray(feats)
    return {"records": recs, "texts": texts, "topics": topics,
            "features_by_iter": {"0": f.tolist(), "1": f.tolist()},
            "n_permutations": 2, "output_dir": str(tmp_path / "out")}


@pytest.fixture
def authorized_cpu(monkeypatch):
    monkeypatch.setattr(cpu_worker, "cpu_analysis_permitted", lambda: True)


# --------------------------------------------------------------------------- CPU path
def test_at3a_authorized_fresh_run_passes_runtime_gate_for_small_workload(tmp_path, authorized_cpu):
    """F8(i)/AC-runtime: the gate must project the *submitted* workload from measured rates,
    not a fixed full-size prior that always exceeds 50% of the timeout."""
    cpu_worker.cpu_analysis_worker(_payload(tmp_path))


def test_at3b_fresh_run_does_not_require_resume_authorization(tmp_path, authorized_cpu):
    """F8(ii): a fresh run with no prior chunks must not self-reject on its own __start__ chunk."""
    cpu_worker.cpu_analysis_worker({**_payload(tmp_path), "require_runtime_gate": False})


def _run_with_bypasses(tmp_path):
    return cpu_worker.cpu_analysis_worker(
        {**_payload(tmp_path), "require_runtime_gate": False, "resume_authorized": True})


def test_at5a_primary_residualized_directions_exported(tmp_path, authorized_cpu):
    """AC1.2: residualized directions for desperation and relaxation vs other affect."""
    _run_with_bypasses(tmp_path)
    idx = json.loads((tmp_path / "out/directions/directions_index.json").read_text())
    for c in ("desperation_versus_other_affect", "relaxation_versus_other_affect"):
        for it in ("0", "1"):
            assert f"{c}__iter_{it}" in idx["directions"], c


def test_at5b_discriminant_family_directions_exported(tmp_path, authorized_cpu):
    """AC2.2: calmness, frustration, anxiety, fear directions by the primaries' procedure."""
    _run_with_bypasses(tmp_path)
    idx = json.loads((tmp_path / "out/directions/directions_index.json").read_text())
    for fam in r1spec.DISCRIMINANT_DIRECTION_FAMILIES:
        assert any(k.startswith(f"{fam}_versus_other_affect__iter_") for k in idx["directions"]), fam


def test_at5c_relaxation_versus_calmness_and_secondary_target(tmp_path, authorized_cpu):
    """AC2.3/AC2.4: relaxation-vs-calmness computed in production; orthogonal target saved."""
    _run_with_bypasses(tmp_path)
    pipe = json.loads((tmp_path / "out/pipeline.json").read_text())
    assert "relaxation_versus_calmness" in pipe["contrasts"]
    assert pipe["direction_cosine_matrix"]["secondary_t013_target"] is not None
    assert list((tmp_path / "out/directions").glob("*orthogonal*.npy"))


def test_at5d_default_bootstrap_matches_frozen_pins(tmp_path, authorized_cpu, monkeypatch):
    """AC2.1: same pins as T011-R1 (n_bootstrap) unless explicitly overridden."""
    seen = {}

    def fake(**kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(cpu_worker, "run_nine_contrast_pipeline", fake)
    with pytest.raises(RuntimeError):
        cpu_worker.cpu_analysis_worker(
            {**_payload(tmp_path), "require_runtime_gate": False, "resume_authorized": True})
    assert seen["n_bootstrap"] == r1spec.STAT_PINS["n_bootstrap"]


@pytest.mark.parametrize("mutation", ["misaligned_texts", "test_partition", "nan", "duplicate_ids"])
def test_at8_input_integrity_refuses(tmp_path, mutation):
    """Input integrity: inputs must be bound to the committed discovery manifests."""
    p = _payload(tmp_path)
    if mutation == "misaligned_texts":
        p["texts"] = list(reversed(p["texts"]))
    elif mutation == "test_partition":
        p["records"] = [dict(r, partition="test") for r in p["records"]]
    elif mutation == "nan":
        f = np.asarray(p["features_by_iter"]["0"])
        f[0, 0] = np.nan
        p["features_by_iter"] = {"0": f.tolist()}
    else:
        p["records"] = p["records"][:-1] + [p["records"][0]]
    with pytest.raises(PreflightError):
        cpu_worker.verify_input_integrity(p)


def test_at8b_primary_neutral_excludes_denoising_neutrals():
    recs = [{"research_category": "denoising_neutral"}, {"research_category": "desperation"},
            {"research_category": "neutral"}]
    include, _ = contrast_mask(recs, "desperation_versus_primary_neutral")
    assert not include[0]


# --------------------------------------------------------------------------- lexical controls
def _tie_free(seed=0):
    rng = np.random.default_rng(seed)
    cats = CATS[:6]
    texts, labels, feats = [], [], []
    for ci, c in enumerate(cats):
        own = _ALPHA[ci * 40:(ci + 1) * 40]
        for _ in range(40):
            texts.append(" ".join(list(rng.choice(_ALPHA[1000:1300], 60)) + list(rng.choice(own, 6))))
            labels.append(1 if c == "desperation" else 0)
            v = rng.normal(size=64)
            v[ci] += 2.0
            feats.append(v)
    return np.asarray(feats), texts, np.asarray(labels)


def test_at6a_lexical_controls_are_distinct_and_not_the_class_direction():
    """AC1.3: >=32 lexical-control directions that are not copies of the affect direction."""
    feats, texts, labels = _tie_free()
    lex = build_lexical_control_ensemble(features=feats, texts=texts, labels=labels, n_directions=32)
    d = np.asarray([x["direction"] for x in lex["directions"]])
    off = np.abs((d @ d.T)[~np.eye(len(d), dtype=bool)])
    cls = unit_difference_of_means(feats, labels)
    assert float(np.median(off)) < 0.5
    assert float(np.median(np.abs(d @ cls))) < 0.5


def test_at6b_tied_lexical_scores_fail_loudly_not_random():
    feats, _texts, labels = _tie_free()
    tied = ["same words here"] * len(labels)
    with pytest.raises(ValueError):
        build_lexical_control_ensemble(features=feats, texts=tied, labels=labels, n_directions=32)


# --------------------------------------------------------------------------- F-N2
def test_at9a_lock_with_placeholder_ensemble_hash_refused(tmp_path):
    path = tmp_path / "lock.json"
    write_fn2_lock(path, build_fn2_lock(lexical_ensemble_sha256="b" * 64))
    with pytest.raises(PreflightError):
        enforce_fn2_lock(path)


def test_at9b_altered_and_resealed_lock_refused(tmp_path):
    """AC3.6: load by a hash pinned outside the lock file."""
    import hashlib

    path = tmp_path / "lock.json"
    write_fn2_lock(path, build_fn2_lock(lexical_ensemble_sha256="c" * 64))
    lk = json.loads(path.read_text())
    lk.pop("lock_sha256")
    lk["ac3_2_magnitude_rule"]["minimum_meaningful_effect"]["floor"] = 0.0
    lk["lock_sha256"] = hashlib.sha256(
        json.dumps(lk, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path.write_text(json.dumps(lk))
    with pytest.raises(PreflightError):
        enforce_fn2_lock(path)


def test_at9c_identical_affect_and_discriminant_shift_is_not_pattern_specific():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 25))
    out = pattern_specificity_metrics(affect_shift=a, discriminant_shift=a.copy(),
                                      random_shifts=[rng.normal(size=(3, 25)) for _ in range(8)])
    assert out["pattern"]["distinct_from_random"] is False or out["pattern"].get("distinct_from_discriminant") is False


def test_at9d_cpu_worker_requires_fn2_lock(tmp_path, authorized_cpu):
    p = {**_payload(tmp_path), "require_runtime_gate": False, "resume_authorized": True}
    p.pop("fn2_lock_path", None)
    with pytest.raises(PreflightError):
        cpu_worker.cpu_analysis_worker(p)


# --------------------------------------------------------------------------- authorization
def test_at7a_launcher_and_worker_authorization_agree(monkeypatch):
    """A launch must be permitted iff the container will be permitted (env as Modal sets it)."""
    monkeypatch.setattr(auth, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "GPU_ENGINEERING_AUTHORIZED", True)
    for k in (auth.PAID_EXECUTE_ENV, auth.GPU_ENGINEERING_EXECUTE_ENV):
        monkeypatch.delenv(k, raising=False)
    launcher_ok = True
    try:
        auth.require_gpu_authorized()
    except PreflightError:
        launcher_ok = False
    assert launcher_ok == auth.gpu_engineering_permitted()


def test_at7b_r1_authorization_cannot_launch_r2(monkeypatch):
    monkeypatch.setattr(r1spec, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(r1spec, "GPU_ENGINEERING_AUTHORIZED", True)
    with pytest.raises(PreflightError):
        auth.require_gpu_authorized()


@pytest.mark.parametrize("job", ["ipr03_r2_gpu_engineering.py", "ipr03_r2_cpu_analysis.py"])
def test_at7c_function_registration_applies_resource_spec(job):
    """single_use_containers / max_containers / startup_timeout must reach app.function."""
    tree = ast.parse((ROOT / "modal_jobs" / job).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", None) == "function"]
    assert calls
    for c in calls:
        names = {k.arg for k in c.keywords}
        starred = any(k.arg is None for k in c.keywords)
        assert starred or {"single_use_containers", "max_containers"} <= names


@pytest.mark.parametrize("job", ["ipr03_r2_gpu_engineering.py", "ipr03_r2_cpu_analysis.py"])
def test_at7d_launch_path_has_lifecycle(job):
    """Monitor, verified termination, billing and retrieval must exist for the launched app."""
    src = (ROOT / "modal_jobs" / job).read_text()
    for needle in ("stop_and_verify", "billing", "retrieve"):
        assert needle in src, needle


# --------------------------------------------------------------------------- GPU path
class _FakeModel:
    def __init__(self):
        import torch

        self.cfg = types.SimpleNamespace(model_dim=32)
        self._p = torch.nn.Parameter(torch.zeros(1))
        self.forward_calls = 0

    def parameters(self):
        yield self._p

    def __call__(self, *a, **k):
        self.forward_calls += 1
        raise NotImplementedError("fixture forward")


def test_at1_pretrained_branch_runs_forward_passes(tmp_path, monkeypatch):
    """P2-F1/P2-F2: >=8 prompts x >=3 doses x (1 + >=32 controls) forwards with routing hooks."""
    pytest.importorskip("torch")
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    model = _FakeModel()
    rng = np.random.default_rng(0)
    try:
        gpu_worker.gpu_engineering_worker({
            "output_dir": str(tmp_path / "g"), "use_pretrained": True, "model_path": "/m",
            "model_factory": lambda _p: model, "activations": rng.normal(size=(40, 32)).tolist(),
            "routed_to_expert": (rng.random(40) > 0.5).tolist()})
    except NotImplementedError:
        pass
    assert model.forward_calls >= 8 * 3 * 33


def test_at2_authorized_worker_refuses_synthetic_mode(tmp_path, monkeypatch):
    """An authorized (paid) GPU run must never return synthetic, hardcoded engineering results."""
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    with pytest.raises(PreflightError):
        gpu_worker.gpu_engineering_worker({"output_dir": str(tmp_path / "g"), "use_pretrained": False})


def test_at2b_no_hardcoded_result_literals_in_production_paths():
    srcs = {p.name: p.read_text() for p in
            (ROOT / "src/routerinterp/representations/ipr03_r2").glob("*.py")}
    offending = []
    for name, s in srcs.items():
        for needle in ('{"A": 0.1, "B": 0.2', '* 0.9,', 'treat_effect = 0.15', '"b" * 64',
                       'results["f9_lexical_specificity"] = "not_met"'):
            if needle in s:
                offending.append((name, needle))
    assert not offending, offending
