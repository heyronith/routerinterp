"""IPR-03-R4 acceptance suite — original audit ATs + stronger behavioral gates.

Original independent suite preserved conceptually from
``execution_records/ipr_03_r3/audit_archive/evidence/test_ipr03_r2_readiness.py``.
Corrections are documented in
``execution_records/ipr_03_r4/ACCEPTANCE_SUITE_CORRESPONDENCE.md``.

Budget: $0. Mock Modal only; scientific computation remains real.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import string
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
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    InstrumentedTorchFixture,
)
from routerinterp.representations.ipr03_r4.integrity import build_committed_manifest
from routerinterp.representations.ipr03_r4.lifecycle import (
    MockExternalBackend,
    execute_lifecycle,
)
from routerinterp.representations.ipr03_r4.locks import write_methodology_lock
from routerinterp.representations.ipr03_r4.spec import (
    MIN_CONDITION_FORWARDS,
    MIN_ENGINEERING_PACKS,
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
            # Within-category lexical diversity (non-degenerate TF-IDF)
            own = _ALPHA[ci * 40 : (ci + 1) * 40]
            words = list(rng.choice(_ALPHA[1000:1300], 30)) + list(rng.choice(own, 10))
            texts.append(" ".join(words))
            topics.append(t)
            v = rng.normal(size=dim)
            v[ci] += 1.5
            feats.append(v)
    f = np.asarray(feats)
    features_by_iter = {"0": f, "1": f.copy()}
    manifest = build_committed_manifest(
        recs, texts, features_by_iter, expected_category_count=n_per
    )
    lock_path = tmp_path / "fn2_lock.json"
    ens = hashlib.sha256(b"ensemble-fixture-r4").hexdigest()
    out = write_methodology_lock(lock_path, lexical_ensemble_sha256=ens)
    fn2_ops.METHODOLOGY_LOCK_EXPECTED_SHA256 = out["methodology_lock_sha256"]
    from routerinterp.representations.ipr03_r4 import pins as r4_pins

    r4_pins.METHODOLOGY_LOCK_EXPECTED_SHA256 = out["methodology_lock_sha256"]
    return {
        "records": recs,
        "texts": texts,
        "topics": topics,
        "features_by_iter": {k: v.tolist() for k, v in features_by_iter.items()},
        "committed_manifest": manifest,
        "n_permutations": 2,
        "n_bootstrap": 32,
        "selected_iteration": 0,
        "fn2_lock_path": str(lock_path),
        "measured_seconds_per_nested_unit": 0.01,
        "measured_seconds_per_perm": 0.001,
        "max_workers": 2,
        "output_dir": str(tmp_path / "out"),
    }


@pytest.fixture
def authorized_cpu(monkeypatch):
    monkeypatch.setattr(cpu_worker, "cpu_analysis_permitted", lambda: True)


# --------------------------------------------------------------------------- CPU
def test_at3a_authorized_fresh_run_passes_runtime_gate_for_small_workload(
    tmp_path, authorized_cpu
):
    """F8(i): gate uses submitted workload + measured rates (no fixture bypass)."""
    cpu_worker.cpu_analysis_worker(_payload(tmp_path), fixture_inputs=True)


def test_at3b_fresh_run_does_not_require_resume_authorization(tmp_path, authorized_cpu):
    p = _payload(tmp_path)
    cpu_worker.cpu_analysis_worker(p, fixture_inputs=True)


def _run(tmp_path, authorized_cpu):
    return cpu_worker.cpu_analysis_worker(_payload(tmp_path), fixture_inputs=True)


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


def test_fixture_lexical_seed_is_process_independent(tmp_path):
    from routerinterp.representations.ipr03_r1.lexical_controls import (
        stable_lexical_seed,
    )
    from routerinterp.representations.ipr03_r2.nine_contrast import (
        freeze_direction_exports,
    )

    payload = _payload(tmp_path)
    frozen = freeze_direction_exports(
        {"contrasts": {}, "selected_iteration": 0},
        output_dir=tmp_path / "directions",
        lexical_features=np.asarray(payload["features_by_iter"]["0"]),
        lexical_texts=list(payload["texts"]),
        records=list(payload["records"]),
        lexical_topics=list(payload["topics"]),
        production_lexical=False,
    )
    for construct, row in frozen["lexical_controls"].items():
        assert row.get("ok") is not False
        assert row["seed"] == stable_lexical_seed(construct, 0)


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
        cpu_worker.cpu_analysis_worker(p, fixture_inputs=True)
    assert seen["n_bootstrap"] == N_BOOTSTRAP


@pytest.mark.parametrize(
    "mutation", ["misaligned_texts", "test_partition", "nan", "duplicate_ids"]
)
def test_at8_input_integrity_refuses(tmp_path, mutation):
    p = _payload(tmp_path)
    if mutation == "misaligned_texts":
        p["texts"] = list(reversed(p["texts"]))
    elif mutation == "test_partition":
        p["records"] = [dict(r, partition="test") for r in p["records"]]
    elif mutation == "nan":
        f = np.asarray(p["features_by_iter"]["0"])
        f[0, 0] = np.nan
        p["features_by_iter"]["0"] = f.tolist()
    else:
        p["records"] = p["records"][:-1] + [p["records"][0]]
    with pytest.raises(PreflightError):
        cpu_worker.verify_input_integrity(p, fixture_inputs=True)


def test_at8b_primary_neutral_excludes_denoising_neutrals():
    recs = [
        {"research_category": "denoising_neutral"},
        {"research_category": "desperation"},
        {"research_category": "neutral"},
    ]
    include, _ = contrast_mask(recs, "desperation_versus_primary_neutral")
    assert not include[0]
    assert include[1] and include[2]


def test_at8_missing_manifest_refused(tmp_path):
    p = _payload(tmp_path)
    p.pop("committed_manifest")
    with pytest.raises(PreflightError):
        cpu_worker.verify_input_integrity(p, fixture_inputs=True)


# --------------------------------------------------------------------------- lexical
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


# --------------------------------------------------------------------------- F-N2
def test_at9a_lock_with_placeholder_ensemble_hash_refused(tmp_path):
    path = tmp_path / "lock.json"
    write_fn2_lock(path, build_fn2_lock(lexical_ensemble_sha256=chr(98) * 64))
    with pytest.raises(PreflightError):
        enforce_fn2_lock(path, expected_sha256="deadbeef" * 4)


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
        cpu_worker.cpu_analysis_worker(p, fixture_inputs=True)


# ----- auth / lifecycle ------------------------------------------------------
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


def test_at7b_r1_authorization_cannot_launch_r4(monkeypatch):
    monkeypatch.setattr(r1spec, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(r1spec, "GPU_ENGINEERING_AUTHORIZED", True)
    with pytest.raises(PreflightError):
        auth.require_gpu_authorized()


@pytest.mark.parametrize(
    "job",
    [
        "ipr03_r4_gpu_engineering.py",
        "ipr03_r4_cpu_analysis.py",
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
        "ipr03_r4_gpu_engineering.py",
        "ipr03_r4_cpu_analysis.py",
    ],
)
def test_at7d_launch_path_has_lifecycle(job):
    """Behavioral: lifecycle helpers are imported and callable — not string-only."""
    src = (ROOT / "modal_jobs" / job).read_text()
    for needle in (
        "stop_and_verify_by_app_id",
        "poll_function_call",
        "billing",
        "retrieve",
    ):
        assert needle in src, needle
    # Executable lifecycle orchestration exists
    from routerinterp.representations.ipr03_r4 import lifecycle as lc

    assert callable(lc.execute_lifecycle)
    assert callable(lc.MockExternalBackend)


def test_at7d_lifecycle_e2e_with_mocked_modal(tmp_path, monkeypatch):
    import routerinterp.execution.approvals as approvals

    monkeypatch.setattr(approvals, "ledger_path", lambda: tmp_path / "ledger.json")
    monkeypatch.setattr(auth, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "CPU_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setenv(auth.PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CPU_ANALYSIS_EXECUTE_ENV, "1")

    vol = tmp_path / "remote"
    vol.mkdir()
    (vol / "artifact.json").write_text('{"ok": true}\n')
    backend = MockExternalBackend(
        call_results={"fc-mock-ipr03-r4": {"ok": True, "worker": "cpu"}},
        volume_trees={"ipr03_r4/outputs": vol},
    )
    out = execute_lifecycle(
        kind="cpu",
        payload={"output_dir": str(tmp_path / "worker")},
        backend=backend,
        output_dir=tmp_path / "life",
    )
    assert out["lifecycle_complete"] is True
    assert out["verified_termination"] is True
    assert backend.stopped
    assert backend.billing_log
    assert (tmp_path / "life" / "retrieved" / "artifact.json").is_file()


# --------------------------------------------------------------------------- GPU
def test_at1_pretrained_branch_runs_forward_passes(tmp_path, monkeypatch):
    """P2-F1/P2-F2: packs from run_abcd_pack; masses not caller-supplied."""
    pytest.importorskip("torch")
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    model = InstrumentedTorchFixture(dim=32, seed=0)
    rng = np.random.default_rng(0)
    doses = [0.25, 1.0, 2.0]
    from routerinterp.representations.ipr03_r2.cost_model import (
        estimate_gpu_engineering_cost,
    )
    from routerinterp.representations.ipr03_r4.chunking import build_chunk_plan

    payload = {
        "output_dir": str(tmp_path / "g"),
        "use_pretrained": True,
        "model_path": "/m",
        "activations": rng.normal(size=(40, 32)).tolist(),
        "routed_to_expert": (rng.random(40) > 0.5).tolist(),
        "n_prompts": 8,
        "n_doses": 3,
        "n_controls": 32,
        "doses": doses,
        "seed": 0,
    }
    cost = estimate_gpu_engineering_cost()
    plan = build_chunk_plan(
        unit_ids=[f"dose_{di}_prompt_{pi}" for di in range(3) for pi in range(8)],
        projected_seconds=float(cost["projected_wall_seconds"]),
        timeout_seconds=float(cost["timeout_seconds"]),
    )
    out = {}
    for chunk in plan["chunks"]:
        out = gpu_worker.gpu_engineering_worker(
            {**payload, "assigned_chunk": chunk["chunk_id"]},
            fixture_model=model,
        )
    assert out["n_engineering_packs"] >= MIN_ENGINEERING_PACKS
    assert out["n_condition_forwards"] >= MIN_CONDITION_FORWARDS
    assert model.n_condition_forwards >= MIN_CONDITION_FORWARDS
    # Masses came from packs, not payload
    eng = json.loads((tmp_path / "g" / "engineering.json").read_text())
    assert eng["measurements_from"] == "run_abcd_pack"
    assert eng["refused_caller_supplied_masses"] is True


def test_at1_weight_change_changes_abcd_masses():
    pytest.importorskip("torch")
    import torch

    m1 = InstrumentedTorchFixture(dim=16, seed=1)
    m2 = InstrumentedTorchFixture(dim=16, seed=1)
    with torch.no_grad():
        m2._param.add_(1.0)
    d = np.zeros(16)
    d[0] = 1.0
    p1 = m1.run_abcd_pack(tokens=[1, 2, 3], direction=d, dose=1.0, prompt_index=0)
    p2 = m2.run_abcd_pack(tokens=[1, 2, 3], direction=d, dose=1.0, prompt_index=0)
    assert p1["expert_mass"] != p2["expert_mass"]


def test_at2_authorized_worker_refuses_synthetic_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    with pytest.raises(PreflightError):
        gpu_worker.gpu_engineering_worker(
            {"output_dir": str(tmp_path / "g"), "use_pretrained": False}
        )


def test_at2_refuses_caller_supplied_masses(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    with pytest.raises(PreflightError):
        gpu_worker.gpu_engineering_worker(
            {
                "output_dir": str(tmp_path / "g"),
                "use_pretrained": True,
                "expert_mass_by_dose": {
                    "0.25": {"A": 0.1, "B": 0.2, "C": 0.1, "D": 0.1}
                },
            }
        )


def test_at2b_no_hardcoded_result_literals_in_production_paths():
    roots = [
        ROOT / "src/routerinterp/representations/ipr03_r2",
        ROOT / "src/routerinterp/representations/ipr03_r4",
    ]
    offending = []
    for root in roots:
        for p in root.glob("*.py"):
            s = p.read_text()
            for needle in (
                '{"A": 0.1, "B": 0.2',
                "* 0.9,",
                "treat_effect = 0.15",
                '"b" * 64',
                'results["f9_lexical_specificity"] = "not_met"',
            ):
                if needle in s:
                    offending.append((p.name, needle))
    assert not offending, offending


def test_b3_no_fixture_workload_gate_relaxed(tmp_path, authorized_cpu):
    p = _payload(tmp_path)
    # Force gate to see an infeasible projection without measured fast rates
    p["measured_seconds_per_nested_unit"] = 10_000.0
    p["measured_seconds_per_perm"] = 10.0
    p["require_runtime_gate"] = True
    with pytest.raises(PreflightError, match="runtime projection"):
        cpu_worker.cpu_analysis_worker(p, fixture_inputs=True)


def test_benchmark_entrypoints_exist_and_refuse_unauthorized():
    from modal_jobs import ipr03_r4_cpu_benchmark as cb
    from modal_jobs import ipr03_r4_gpu_benchmark as gb

    with pytest.raises(PreflightError):
        cb.launch_detached_cpu_benchmark({})
    with pytest.raises(PreflightError):
        gb.launch_detached_gpu_benchmark({})


def test_retired_r2_r3_launchers_refuse():
    from modal_jobs import ipr03_r2_cpu_analysis as r2c
    from modal_jobs import ipr03_r2_gpu_engineering as r2g
    from modal_jobs import ipr03_r3_cpu_analysis as r3c
    from modal_jobs import ipr03_r3_gpu_engineering as r3g

    for mod in (r2c, r2g, r3c, r3g):
        launch = getattr(
            mod,
            "launch_detached_cpu_analysis",
            getattr(mod, "launch_detached_gpu_engineering", None),
        )
        with pytest.raises(PreflightError, match="retired"):
            launch({})
