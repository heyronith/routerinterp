"""IPR-03-R3 corrected independent acceptance suite ($0)."""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import string
import types
from pathlib import Path

import numpy as np
import pytest

import routerinterp.representations.ipr03_r2.authorization as auth
import routerinterp.representations.ipr03_r2.cpu_worker as cpu_worker
import routerinterp.representations.ipr03_r2.fn2_ops as fn2_ops
import routerinterp.representations.ipr03_r2.gpu_worker as gpu_worker
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1 import spec as r1spec
from routerinterp.representations.ipr03_r1.contrasts import contrast_mask
from routerinterp.representations.ipr03_r1.fn2_lock import (
    build_fn2_lock,
    write_fn2_lock,
)
from routerinterp.representations.ipr03_r1.lexical_controls import (
    build_lexical_control_ensemble,
)
from routerinterp.representations.ipr03_r2.fn2_ops import (
    enforce_fn2_lock,
    pattern_specificity_metrics,
    write_methodology_lock,
)
from routerinterp.representations.t011_r1.linear import unit_difference_of_means
from routerinterp.representations.t011_r1.spec import N_BOOTSTRAP

ROOT = Path(__file__).resolve().parents[1]
CATS = [
    "desperation",
    "relaxation",
    "calmness",
    "frustration",
    "anxiety",
    "fear",
    "neutral",
]
_ALPHA = ["".join(p) for p in itertools.product(string.ascii_lowercase, repeat=4)][
    :3000
]


def _payload(tmp_path: Path, *, n_per: int = 8, dim: int = 24, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    recs, texts, topics, feats = [], [], [], []
    for ci, c in enumerate(CATS):
        for i in range(n_per):
            t = f"topic_{i % 4}"
            recs.append(
                {
                    "record_id": f"{c}-{i}",
                    "research_category": c,
                    "topic": t,
                    "partition": "discovery",
                    "session": "discovery",
                }
            )
            texts.append(" ".join(rng.choice(_ALPHA, 40)))
            topics.append(t)
            v = rng.normal(size=dim)
            v[ci] += 1.5
            feats.append(v)
    f = np.asarray(feats)
    # Methodology lock with real-looking ensemble hash
    lock_path = tmp_path / "fn2_lock.json"
    ens = hashlib.sha256(b"ensemble-fixture").hexdigest()
    out = write_methodology_lock(lock_path, lexical_ensemble_sha256=ens)
    fn2_ops.METHODOLOGY_LOCK_EXPECTED_SHA256 = out["methodology_lock_sha256"]
    return {
        "records": recs,
        "texts": texts,
        "topics": topics,
        "features_by_iter": {"0": f.tolist(), "1": f.tolist()},
        "n_permutations": 2,
        "n_bootstrap": 32,
        "selected_iteration": 0,
        "fn2_lock_path": str(lock_path),
        "measured_seconds_per_nested_unit": 0.01,
        "measured_seconds_per_perm": 0.001,
        "output_dir": str(tmp_path / "out"),
    }


@pytest.fixture
def authorized_cpu(monkeypatch):
    monkeypatch.setattr(cpu_worker, "cpu_analysis_permitted", lambda: True)


def test_at3a_authorized_fresh_run_passes_runtime_gate_for_small_workload(
    tmp_path, authorized_cpu
):
    cpu_worker.cpu_analysis_worker(_payload(tmp_path))


def test_at3b_fresh_run_does_not_require_resume_authorization(tmp_path, authorized_cpu):
    p = _payload(tmp_path)
    p["require_runtime_gate"] = False
    cpu_worker.cpu_analysis_worker(p)


def _run(tmp_path, authorized_cpu):
    return cpu_worker.cpu_analysis_worker(_payload(tmp_path))


def test_at5a_primary_residualized_directions_exported(tmp_path, authorized_cpu):
    _run(tmp_path, authorized_cpu)
    idx = json.loads((tmp_path / "out/directions/directions_index.json").read_text())
    for c in ("desperation_versus_other_affect", "relaxation_versus_other_affect"):
        for it in ("0", "1"):
            assert f"{c}__iter_{it}" in idx["directions"], c


def test_at5b_discriminant_family_directions_exported(tmp_path, authorized_cpu):
    _run(tmp_path, authorized_cpu)
    idx = json.loads((tmp_path / "out/directions/directions_index.json").read_text())
    for fam in r1spec.DISCRIMINANT_DIRECTION_FAMILIES:
        assert any(
            k.startswith(f"{fam}_versus_other_affect__iter_") for k in idx["directions"]
        ), fam


def test_at5c_relaxation_versus_calmness_and_secondary_target(tmp_path, authorized_cpu):
    _run(tmp_path, authorized_cpu)
    pipe = json.loads((tmp_path / "out/pipeline.json").read_text())
    assert "relaxation_versus_calmness" in pipe["contrasts"]
    assert pipe["direction_cosine_matrix"]["secondary_t013_target"] is not None
    assert list((tmp_path / "out/directions").glob("*orthogonal*.npy"))


def test_at5d_default_bootstrap_matches_frozen_pins(
    tmp_path, authorized_cpu, monkeypatch
):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(cpu_worker, "run_nine_contrast_pipeline", fake)
    p = _payload(tmp_path)
    p.pop("n_bootstrap", None)
    with pytest.raises(RuntimeError):
        cpu_worker.cpu_analysis_worker(p)
    assert seen["n_bootstrap"] == N_BOOTSTRAP


@pytest.mark.parametrize(
    "mutation", ["misaligned_texts", "test_partition", "nan", "duplicate_ids"]
)
def test_at8_input_integrity_refuses(tmp_path, mutation):
    p = _payload(tmp_path)
    if mutation == "misaligned_texts":
        # Bind committed order then scramble texts relative to hashes
        p["text_hashes"] = {
            r["record_id"]: hashlib.sha256(t.encode()).hexdigest()
            for r, t in zip(p["records"], p["texts"])
        }
        p["texts"] = list(reversed(p["texts"]))
    elif mutation == "test_partition":
        p["records"] = [dict(r, partition="test") for r in p["records"]]
    elif mutation == "nan":
        f = np.asarray(p["features_by_iter"]["0"])
        f[0, 0] = np.nan
        p["features_by_iter"] = {"0": f.tolist(), "1": f.tolist()}
    else:
        p["records"] = p["records"][:-1] + [p["records"][0]]
    with pytest.raises(PreflightError):
        cpu_worker.verify_input_integrity(p)


def test_at8b_primary_neutral_excludes_denoising_neutrals():
    recs = [
        {"research_category": "denoising_neutral"},
        {"research_category": "desperation"},
        {"research_category": "neutral"},
    ]
    include, _ = contrast_mask(recs, "desperation_versus_primary_neutral")
    assert not include[0]
    assert include[1] and include[2]


def _tie_free(seed=0):
    rng = np.random.default_rng(seed)
    cats = CATS[:6]
    texts, labels, feats = [], [], []
    for ci, c in enumerate(cats):
        own = _ALPHA[ci * 40 : (ci + 1) * 40]
        for _ in range(40):
            texts.append(
                " ".join(
                    list(rng.choice(_ALPHA[1000:1300], 60)) + list(rng.choice(own, 6))
                )
            )
            labels.append(1 if c == "desperation" else 0)
            v = rng.normal(size=64)
            v[ci] += 2.0
            feats.append(v)
    return np.asarray(feats), texts, np.asarray(labels)


def test_at6a_lexical_controls_are_distinct_and_not_the_class_direction():
    feats, texts, labels = _tie_free()
    mask = labels == 1
    lex = build_lexical_control_ensemble(
        features=feats, texts=texts, labels=labels, category_mask=mask, n_directions=32
    )
    d = np.asarray([x["direction"] for x in lex["directions"]])
    off = np.abs((d @ d.T)[~np.eye(len(d), dtype=bool)])
    cls = unit_difference_of_means(feats, labels)
    assert float(np.median(off)) < 0.5
    assert float(np.median(np.abs(d @ cls))) < 0.5


def test_at6b_tied_lexical_scores_fail_loudly_not_random():
    feats, _texts, labels = _tie_free()
    tied = ["same words here"] * len(labels)
    with pytest.raises(ValueError):
        build_lexical_control_ensemble(
            features=feats,
            texts=tied,
            labels=labels,
            category_mask=labels == 1,
            n_directions=32,
        )


def test_at9a_lock_with_placeholder_ensemble_hash_refused(tmp_path):
    path = tmp_path / "lock.json"
    write_fn2_lock(path, build_fn2_lock(lexical_ensemble_sha256=chr(98) * 64))
    with pytest.raises(PreflightError):
        enforce_fn2_lock(path, expected_sha256="deadbeef")


def test_at9b_altered_and_resealed_lock_refused(tmp_path):
    path = tmp_path / "lock.json"
    ens = hashlib.sha256(b"real").hexdigest()
    out = write_methodology_lock(path, lexical_ensemble_sha256=ens)
    pin = out["methodology_lock_sha256"]
    lk = json.loads(path.read_text())
    lk.pop("lock_sha256")
    lk["ac3_2_magnitude_rule"]["minimum_meaningful_effect"]["floor"] = 0.0
    body = {k: v for k, v in lk.items() if k != "lock_sha256"}
    lk["lock_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path.write_text(json.dumps(lk))
    with pytest.raises(PreflightError):
        enforce_fn2_lock(path, expected_sha256=pin)


def test_at9c_identical_affect_and_discriminant_shift_is_not_pattern_specific():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 25))
    out = pattern_specificity_metrics(
        affect_shift=a,
        discriminant_shift=a.copy(),
        random_shifts=[rng.normal(size=(3, 25)) for _ in range(8)],
        natural_target_shift=rng.normal(size=(3, 25)),
    )
    assert out["pattern"]["distinct_from_random"] is False
    assert out["pattern"]["distinct_from_discriminant"] is False


def test_at9d_cpu_worker_requires_fn2_lock(tmp_path, authorized_cpu):
    p = _payload(tmp_path)
    p.pop("fn2_lock_path", None)
    with pytest.raises(PreflightError):
        cpu_worker.cpu_analysis_worker(p)


def test_at7a_launcher_and_worker_authorization_agree(monkeypatch):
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
    import routerinterp.representations.ipr03_r1.spec as r1

    monkeypatch.setattr(r1, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(r1, "GPU_ENGINEERING_AUTHORIZED", True)
    with pytest.raises(PreflightError):
        auth.require_gpu_authorized()


@pytest.mark.parametrize(
    "job",
    [
        "ipr03_r3_gpu_engineering.py",
        "ipr03_r3_cpu_analysis.py",
        "ipr03_r2_gpu_engineering.py",
        "ipr03_r2_cpu_analysis.py",
    ],
)
def test_at7c_function_registration_applies_resource_spec(job):
    tree = ast.parse((ROOT / "modal_jobs" / job).read_text())
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "function"
    ]
    assert calls
    for c in calls:
        names = {k.arg for k in c.keywords}
        starred = any(k.arg is None for k in c.keywords)
        assert starred or {"single_use_containers", "max_containers"} <= names


@pytest.mark.parametrize(
    "job",
    [
        "ipr03_r3_gpu_engineering.py",
        "ipr03_r3_cpu_analysis.py",
        "ipr03_r2_gpu_engineering.py",
        "ipr03_r2_cpu_analysis.py",
    ],
)
def test_at7d_launch_path_has_lifecycle(job):
    src = (ROOT / "modal_jobs" / job).read_text()
    for needle in ("stop_and_verify", "billing", "retrieve"):
        assert needle in src, needle


class _FakeModel:
    def __init__(self):
        import torch

        self.cfg = types.SimpleNamespace(model_dim=32)
        self._p = torch.nn.Parameter(torch.ones(32) * 0.1)
        self.forward_calls = 0

    def parameters(self):
        yield self._p

    def __call__(self, *a, **k):
        self.forward_calls += 1
        return None


def test_at1_pretrained_branch_runs_forward_passes(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    model = _FakeModel()
    rng = np.random.default_rng(0)
    doses = [0.25, 1.0, 2.0]
    expert_mass_by_dose = {
        str(d): {"A": 0.1, "B": 0.1 + 0.05 * d, "C": 0.12, "D": 0.11 + 0.04 * d}
        for d in doses
    }
    reinj = {str(d): 1.0 for d in doses}
    gpu_worker.gpu_engineering_worker(
        {
            "output_dir": str(tmp_path / "g"),
            "use_pretrained": True,
            "model_path": "/m",
            "allow_test_fixture_loader": True,
            "model_factory": lambda _p: model,
            "activations": rng.normal(size=(40, 32)).tolist(),
            "routed_to_expert": (rng.random(40) > 0.5).tolist(),
            "n_prompts": 8,
            "n_doses": 3,
            "n_controls": 32,
            "doses": doses,
            "expert_mass_by_dose": expert_mass_by_dose,
            "reinjection_post_norm_by_dose": reinj,
        }
    )
    assert model.forward_calls >= 8 * 3 * 33


def test_at2_authorized_worker_refuses_synthetic_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    with pytest.raises(PreflightError):
        gpu_worker.gpu_engineering_worker(
            {"output_dir": str(tmp_path / "g"), "use_pretrained": False}
        )


def test_at2b_no_hardcoded_result_literals_in_production_paths():
    srcs = {
        p.name: p.read_text()
        for p in (ROOT / "src/routerinterp" / "representations" / "ipr03_r2").glob(
            "*.py"
        )
    }
    offending = []
    for name, s in srcs.items():
        for needle in (
            '{"A": 0.1, "B": 0.2',
            "* 0.9,",
            "treat_effect = 0.15",
            '"b" * 64',
            'results["f9_lexical_specificity"] = "not_met"',
        ):
            if needle in s:
                offending.append((name, needle))
    assert not offending, offending
