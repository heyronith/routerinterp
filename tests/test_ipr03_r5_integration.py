"""IPR-03-R5 production integration preparation checks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.lexical_controls import (
    build_lexical_control_ensemble,
    stable_lexical_seed,
)
from routerinterp.representations.ipr03_r2 import cpu_worker
from routerinterp.representations.ipr03_r2.nine_contrast import freeze_direction_exports
from routerinterp.representations.ipr03_r4 import engineering_model, spec
from routerinterp.representations.ipr03_r5 import aggregation
from routerinterp.representations.ipr03_r5.engineering_inputs import (
    authenticate_engineering_inputs,
)
from routerinterp.representations.ipr03_r5.lifecycle import (
    mark_initial_billing_provisional,
    settlement_recheck,
)
from routerinterp.representations.ipr03_r5.optimization import lexical_matrix_cache
from routerinterp.representations.ipr03_r5.planning import stage_plan
from routerinterp.representations.ipr03_r5.routing import (
    audit_routing_trace_directory,
    dense_last_token_weights,
    matched_pair_routing,
)

ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = Path("/tmp/ipr03_r5_volume/T012-B-routing-extraction-pilot")


def _binding() -> dict:
    return aggregation.input_binding(
        records=[{"record_id": "r0", "research_category": "fear"}],
        texts=["text"],
        features_by_iter={0: np.zeros((1, 2))},
        n_bootstrap=2000,
        n_permutations=200,
        selected_iteration=0,
    )


def _write_unit(root: Path, unit_id: str, binding: dict, *, ok: bool = True) -> None:
    path = aggregation.unit_checkpoint_path(root, unit_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ok": ok, "unit": unit_id}) + "\n")
    aggregation.bind_unit_checkpoint(root, unit_id=unit_id, binding=binding)


def test_authorization_remains_disabled():
    assert spec.PAID_EXECUTION_AUTHORIZED is False
    assert spec.CPU_ANALYSIS_AUTHORIZED is False
    assert spec.GPU_ENGINEERING_AUTHORIZED is False
    assert spec.HARDWARE_BENCHMARK_AUTHORIZED is False


def test_frozen_workload_has_105_units_and_rejects_changes():
    units = aggregation.require_frozen_workload(
        contrasts=aggregation.REQUIRED_CONTRASTS,
        iterations=aggregation.FROZEN_ITERATIONS,
        n_bootstrap=2000,
        n_permutations=200,
    )
    assert len(units) == 105
    with pytest.raises(PreflightError, match="iterations"):
        aggregation.require_frozen_workload(
            contrasts=aggregation.REQUIRED_CONTRASTS,
            iterations=(0, 1),
            n_bootstrap=2000,
            n_permutations=200,
        )
    with pytest.raises(PreflightError, match="bootstrap"):
        aggregation.require_frozen_workload(
            contrasts=aggregation.REQUIRED_CONTRASTS,
            iterations=aggregation.FROZEN_ITERATIONS,
            n_bootstrap=32,
            n_permutations=200,
        )
    with pytest.raises(PreflightError, match="permutation"):
        aggregation.require_frozen_workload(
            contrasts=aggregation.REQUIRED_CONTRASTS,
            iterations=aggregation.FROZEN_ITERATIONS,
            n_bootstrap=2000,
            n_permutations=199,
        )


def test_full_multi_chunk_completion_and_incomplete_refusal(tmp_path):
    binding = _binding()
    aggregation.initialize_binding(tmp_path, binding)
    expected = ["a__iter_0", "a__iter_1", "b__iter_0", "b__iter_1"]
    chunks = {"chunk_0000": expected[:2], "chunk_0001": expected[2:]}
    for unit_id in chunks["chunk_0000"]:
        _write_unit(tmp_path, unit_id, binding)
    aggregation.bind_chunk_checkpoint(
        tmp_path,
        chunk_id="chunk_0000",
        unit_ids=chunks["chunk_0000"],
        binding=binding,
    )
    partial = aggregation.aggregate_complete_workload(
        tmp_path,
        binding=binding,
        expected_unit_ids=expected,
        expected_chunk_ids=list(chunks),
        require_complete=False,
    )
    assert partial["complete"] is False
    assert partial["direction_export"] is False
    assert partial["artifact_lock"] is False
    with pytest.raises(PreflightError, match="incomplete CPU workload"):
        aggregation.aggregate_complete_workload(
            tmp_path,
            binding=binding,
            expected_unit_ids=expected,
            expected_chunk_ids=list(chunks),
        )

    for unit_id in chunks["chunk_0001"]:
        _write_unit(tmp_path, unit_id, binding)
    aggregation.bind_chunk_checkpoint(
        tmp_path,
        chunk_id="chunk_0001",
        unit_ids=chunks["chunk_0001"],
        binding=binding,
    )
    complete = aggregation.aggregate_complete_workload(
        tmp_path,
        binding=binding,
        expected_unit_ids=expected,
        expected_chunk_ids=list(chunks),
    )
    assert complete["complete"] is True
    assert complete["n_units"] == 4


def test_corrupted_checkpoint_is_refused(tmp_path):
    binding = _binding()
    aggregation.initialize_binding(tmp_path, binding)
    _write_unit(tmp_path, "a__iter_0", binding)
    aggregation.bind_chunk_checkpoint(
        tmp_path, chunk_id="chunk_0000", unit_ids=["a__iter_0"], binding=binding
    )
    path = aggregation.unit_checkpoint_path(tmp_path, "a__iter_0")
    path.write_text(json.dumps({"ok": True, "unit": "tampered"}) + "\n")
    with pytest.raises(PreflightError, match="content-hash"):
        aggregation.aggregate_complete_workload(
            tmp_path,
            binding=binding,
            expected_unit_ids=["a__iter_0"],
            expected_chunk_ids=["chunk_0000"],
        )


def test_duplicate_units_across_chunks_are_refused(tmp_path):
    binding = _binding()
    aggregation.initialize_binding(tmp_path, binding)
    _write_unit(tmp_path, "a__iter_0", binding)
    aggregation.bind_chunk_checkpoint(
        tmp_path, chunk_id="chunk_0000", unit_ids=["a__iter_0"], binding=binding
    )
    with pytest.raises(PreflightError, match="duplicate"):
        aggregation.bind_chunk_checkpoint(
            tmp_path, chunk_id="chunk_0001", unit_ids=["a__iter_0"], binding=binding
        )


def test_checkpoint_binding_rejects_different_workload(tmp_path):
    binding = _binding()
    aggregation.initialize_binding(tmp_path, binding)
    other = {**binding, "binding_sha256": "0" * 64}
    with pytest.raises(PreflightError, match="binding differs"):
        aggregation.initialize_binding(tmp_path, other)


def test_lexical_seed_is_stable_across_hash_seeds():
    code = (
        "from routerinterp.representations.ipr03_r1.lexical_controls import "
        "stable_lexical_seed; print(stable_lexical_seed('desperation', 1))"
    )
    values = []
    for hash_seed in ("1", "12345"):
        env = {
            **os.environ,
            "PYTHONHASHSEED": hash_seed,
            "PYTHONPATH": str(ROOT / "src"),
        }
        values.append(
            subprocess.check_output(
                [sys.executable, "-c", code], env=env, text=True
            ).strip()
        )
    assert values[0] == values[1] == str(stable_lexical_seed("desperation", 1))


def _lexical_fixture():
    rng = np.random.default_rng(4)
    n = 60
    records = []
    texts = []
    topics = []
    features = rng.normal(size=(n, 24))
    vocab = [f"word{i}" for i in range(12)]
    for i in range(n):
        construct = "desperation" if i < 30 else "relaxation"
        records.append(
            {"record_id": f"{construct}-{i}", "research_category": construct}
        )
        words = list(rng.choice(vocab, size=10 + (i % 17), replace=True))
        words += ["shared"] * (1 + (i * 7) % 9)
        texts.append(" ".join(words))
        topics.append(f"topic_{i % 10}")
        features[i, 0] += len(words) / 10.0
    return records, texts, topics, features


def test_deterministic_lexical_exports_use_intervention_iteration(tmp_path):
    records, texts, topics, features = _lexical_fixture()
    other = features + np.random.default_rng(9).normal(size=features.shape)
    pipeline = {"contrasts": {}, "selected_iteration": 1}
    outputs = []
    for name in ("first", "second"):
        frozen = freeze_direction_exports(
            pipeline,
            output_dir=tmp_path / name,
            lexical_texts=texts,
            records=records,
            lexical_features_by_iter={0: other, 1: features},
            lexical_topics=topics,
            production_lexical=True,
        )
        outputs.append(frozen["lexical_controls"])
        assert set(frozen["lexical_controls"]) == {"desperation", "relaxation"}
        for construct, item in frozen["lexical_controls"].items():
            assert not item.get("criterion_unmet"), item
            assert item["iteration"] == 1
            assert item["seed"] == stable_lexical_seed(construct, 1)
            exported = json.loads(
                (tmp_path / name / f"lexical_{construct}.json").read_text()
            )
            assert exported["activation_iteration"] == 1
            assert exported["held_out_predictability_required"] is True
            assert all(
                row["held_out_lexical_predictability"] > 0
                for row in exported["directions"]
            )
    assert outputs[0] == outputs[1]


def test_lexical_controls_record_held_out_predictability():
    records, texts, topics, features = _lexical_fixture()
    mask = np.asarray([r["research_category"] == "desperation" for r in records])
    result = build_lexical_control_ensemble(
        features=features,
        texts=texts,
        labels=mask.astype(int),
        category_mask=mask,
        seed=stable_lexical_seed("desperation", 1),
        construct="desperation",
        iteration=1,
        topics=topics,
        require_held_out_predictability=True,
    )
    assert result["n_directions"] == 32
    assert all(
        item["evaluation"] == "topic_held_out_out_of_fold_projection"
        for item in result["directions"]
    )


def test_lexical_matrix_cache_matches_reference():
    from routerinterp.representations.t011_r1 import nested

    train = ["alpha beta gamma", "beta delta", "gamma alpha"]
    test = ["alpha delta"]
    reference = nested.fit_lexical_matrices(train, test, kind="tfidf")
    with lexical_matrix_cache() as cache:
        first = nested.fit_lexical_matrices(train, test, kind="tfidf")
        second = nested.fit_lexical_matrices(train, test, kind="tfidf")
    assert np.array_equal(reference[0], first[0])
    assert np.array_equal(reference[1], second[1])
    assert cache.hits == 1


def _site(indices, weights):
    return {
        "expert_indices": [[indices]],
        "routing_weights": [[weights]],
        "iteration": 1,
    }


def test_last_story_token_window_uses_layers_8_to_10():
    sites = {}
    for layer, expert in ((8, 1), (9, 2), (10, 3)):
        sites[f"iter1_layer{layer}"] = {
            "expert_indices": [[[5, 6], [expert, 7]]],
            "routing_weights": [[[0.5, 0.5], [0.6, 0.4]]],
            "iteration": 1,
            "layer": layer,
        }
    sites["iter0_layer8"] = {
        "expert_indices": [[[9, 9]]],
        "routing_weights": [[[1.0, 0.0]]],
        "iteration": 0,
        "layer": 8,
    }
    profile = dense_last_token_weights(
        {"routing": {"sites": sites}}, iteration=1, token_position=1
    )
    assert profile.shape == (3, 25)
    assert profile[0, 1] == pytest.approx(0.6)
    assert profile[1, 2] == pytest.approx(0.6)
    assert profile[2, 3] == pytest.approx(0.6)
    assert profile[0, 9] == 0.0


def test_matched_pair_routing_uses_pairs_and_reports_attrition():
    records = [
        {
            "record_id": "p1",
            "research_category": "desperation",
            "topic": "t1",
            "token_ids": [1, 5],
        },
        {
            "record_id": "n1",
            "research_category": "frustration",
            "topic": "t1",
            "token_ids": [2, 5],
        },
        {
            "record_id": "p2",
            "research_category": "desperation",
            "topic": "t2",
            "token_ids": [1, 6],
        },
        {
            "record_id": "n2",
            "research_category": "frustration",
            "topic": "t3",
            "token_ids": [1, 7],
        },
    ]
    tokens = {r["record_id"]: r["token_ids"] for r in records}
    positive = np.zeros((3, 25))
    positive[:, 4] = 1.0
    negative = np.zeros((3, 25))
    negative[:, 4] = 0.25
    unmatched_positive = np.full((3, 25), 9.0)
    result = matched_pair_routing(
        records,
        tokenizer_ids_by_record=tokens,
        profiles={"p1": positive, "n1": negative, "p2": unmatched_positive},
        intervention_iteration=0,
    )
    row = result["contrasts"]["desperation_versus_frustration"]
    assert result["measurement_iteration"] == 1
    assert result["layers"] == [8, 9, 10]
    assert row["n_pairs_with_routing"] == 1
    assert np.asarray(row["signed_routing_difference"])[0, 4] == pytest.approx(0.75)
    assert "p2" in row["unmatched_record_ids"]
    assert "n2" in row["unmatched_record_ids"]
    assert row["pairs"][0]["positive_record_id"] == "p1"
    missing = result["contrasts"]["desperation_versus_anxiety"]
    assert missing["status"] == "missing_category_traces"
    assert missing["signed_routing_difference"] is None
    assert "anxiety" in result["missing_categories"]


@pytest.mark.skipif(not TRACE_DIR.is_dir(), reason="downloaded T012 traces unavailable")
def test_downloaded_trace_audit_and_engineering_authentication():
    audit = audit_routing_trace_directory(TRACE_DIR)
    assert audit["n_routing_files_present"] == 120
    assert audit["missing_natural_categories"] == ["anxiety", "fear"]
    assert "not original extraction-time seals" in audit["hash_statement"]
    from routerinterp.representations.ipr03_r4.benchmark import (
        load_authenticated_discovery,
    )

    data = load_authenticated_discovery()
    authenticated = authenticate_engineering_inputs(
        {
            "activations": data["features_by_iter"][0].tolist(),
            "activation_record_ids": [r["record_id"] for r in data["records"]],
        },
        trace_dir=TRACE_DIR,
        intervention_iteration=0,
    )
    assert authenticated["selected_expert_id"] == 4
    assert authenticated["routing_measurement_iteration"] == 1
    labels = np.asarray(authenticated["routed_to_expert"])
    assert int(labels.sum()) >= 20
    assert int((~labels).sum()) >= 20
    assert len(authenticated["evaluation_record_ids"]) >= 8


def test_engineering_authentication_rejects_changed_activation(tmp_path):
    from routerinterp.representations.ipr03_r4.benchmark import (
        load_authenticated_discovery,
    )

    data = load_authenticated_discovery()
    activations = np.array(data["features_by_iter"][0], copy=True)
    activations[0, 0] += 1.0
    with pytest.raises(PreflightError, match="differs from committed evidence"):
        authenticate_engineering_inputs(
            {
                "activations": activations.tolist(),
                "activation_record_ids": [r["record_id"] for r in data["records"]],
            },
            trace_dir=tmp_path,
            intervention_iteration=0,
        )


def test_production_gpu_has_no_arbitrary_token_fallback():
    source = (
        ROOT / "src/routerinterp/representations/ipr03_r2/gpu_worker.py"
    ).read_text()
    assert "production GPU engineering requires authenticated token batches" in source
    assert "if fixture_model is not None and not token_batches" in source


def test_paired_prompt_comparison():
    result = engineering_model.paired_prompt_comparison(
        [0.5, 0.3], [[0.1, 0.2], [0.0, 0.1]]
    )
    assert result["unit"] == "prompt"
    assert result["prompts"][0]["paired_difference"] == pytest.approx(0.35)
    assert result["prompts"][1]["paired_difference"] == pytest.approx(0.25)


def test_cpu_worker_uses_process_pool():
    source = Path(cpu_worker.__file__).read_text()
    assert "ProcessPoolExecutor" in source
    assert "ThreadPoolExecutor" not in source


def test_settlement_recheck_required_before_reconciliation(tmp_path):
    (tmp_path / "billing.json").write_text(
        json.dumps({"app_id": "ap-test", "measured_usd": 0.02706930})
    )
    with pytest.raises(PreflightError, match="provisional"):
        settlement_recheck("ap-test", tmp_path, observations=[])
    provisional = mark_initial_billing_provisional(tmp_path)
    assert provisional["status"] == "provisional"
    with pytest.raises(PreflightError, match="unstable"):
        settlement_recheck(
            "ap-test",
            tmp_path,
            observations=[
                {"app_id": "ap-test", "measured_usd": 0.02706930},
                {"app_id": "ap-test", "measured_usd": 0.04886580},
            ],
        )
    settled = settlement_recheck(
        "ap-test",
        tmp_path,
        observations=[
            {"app_id": "ap-test", "measured_usd": 0.04886580},
            {"app_id": "ap-test", "measured_usd": 0.04886580},
        ],
    )
    assert settled["settled"] is True
    assert settled["settled_measured_usd"] == "0.0488658"


def test_stage_plan_separates_three_stages():
    plan = stage_plan(600)
    assert set(plan["stages"]) == {
        "cpu_statistical_analysis",
        "gpu_engineering_validation",
        "routing_trace_audit_and_reextraction",
    }
    gpu = plan["stages"]["gpu_engineering_validation"]
    assert gpu["model_load_seconds_per_invocation"] == pytest.approx(44.428648441)
    assert gpu["n_condition_forwards"] == 3168
    assert plan["stages"]["cpu_statistical_analysis"]["n_bootstrap"] == 2000
    routing_stage = plan["stages"]["routing_trace_audit_and_reextraction"]
    reextraction = routing_stage["reextraction"]
    assert reextraction["required"] is True
    assert reextraction["n_records"] == 600
    assert plan["paid_execution_authorized"] is False


def test_stage_entrypoints_refuse_unauthorized_execution():
    for stage in (
        "cpu_statistical_analysis",
        "gpu_engineering_validation",
        "routing_trace_audit",
    ):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "modal_jobs/ipr03_r5_stages.py"),
                "--stage",
                stage,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2
        assert (
            "not authorized" in result.stderr
            or "requires an invocation identity" in result.stderr
        )
