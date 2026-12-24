"""Production calibration worker. Pretrained Path-C load; evaluation locked."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_calibration.authorization import (
    refuse_prospective_evaluation,
    require_calibration_authorized,
)
from routerinterp.representations.ipr03_calibration.comparison import (
    compare_numerical_policies,
)
from routerinterp.representations.ipr03_calibration.doses import (
    require_calibration_states,
    select_prospective_doses,
)
from routerinterp.representations.ipr03_calibration.jacobian import (
    construct_policy_direction,
    isolate_gradient_verification,
    verify_policy_gradient,
)
from routerinterp.representations.ipr03_calibration.numerical import (
    apply_execution_settings,
    apply_policy_dtype,
    freeze_model_parameters,
    measure_peak_memory,
    reset_peak_memory,
    snapshot_authenticated_weights,
    synchronize_device,
    verify_attention_backend_compatibility,
    verify_loaded_native_precision,
    verify_native_checkpoint_precision,
)
from routerinterp.representations.ipr03_calibration.partitions import (
    reserve_topic_aware_partitions,
)
from routerinterp.representations.ipr03_calibration.spec import (
    CALIBRATION_STAGES,
    N_CALIBRATION_PROMPTS,
    N_FINITE_DIFFERENCE_CHECKS,
    NUMERICAL_POLICIES,
    TARGET_EXPERT_ID,
)
from routerinterp.representations.ipr03_r1.infrastructure import (
    write_chunk_checkpoint,
)
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_r4.engineering_model import (
    load_verified_path_c_engineering_model,
)
from routerinterp.representations.ipr03_remediation.jacobian import (
    _run_to_intervention_site,
    _token_batch,
)
from routerinterp.representations.t011_r2.t010_reuse import resolve_model_artifact_dir


def load_calibration_model(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    if payload.get("allow_test_fixture_loader") or "model_factory" in payload:
        raise PreflightError(
            "production calibration worker refuses fixture privileges in the payload"
        )
    if fixture_model is not None:
        freeze_model_parameters(fixture_model)
        native = {
            "ok": True,
            "verified_before_bf16_conversion": True,
            "conversion_applied": False,
            "source": "in_memory_fixture",
            "native_floating_dtypes": sorted(
                {
                    str(param.dtype)
                    for param in fixture_model.parameters()
                    if param.is_floating_point() and not param.is_complex()
                }
            ),
        }
        snap = snapshot_authenticated_weights(fixture_model)
        attention = {
            "loaded_backends_recorded": True,
            "per_policy_verification_deferred_until_runtime": True,
        }
        return fixture_model, {
            "fixture": True,
            "pretrained": False,
            "native_checkpoint_precision": native,
            "authenticated_snapshot": snap,
            "attention_backend_compatibility": attention,
        }
    model_path = payload.get("model_path")
    if not model_path:
        raise PreflightError("pretrained calibration requires model_path")
    artifact = resolve_model_artifact_dir(str(model_path))
    native = verify_native_checkpoint_precision(artifact)
    adapter = load_verified_path_c_engineering_model(str(artifact))
    freeze_model_parameters(adapter.model)
    loaded = verify_loaded_native_precision(adapter.model, native)
    snap = snapshot_authenticated_weights(adapter.model)
    attention = {
        "loaded_backends_recorded": True,
        "per_policy_verification_deferred_until_runtime": True,
    }
    meta = dict(adapter.load_meta)
    meta["pretrained"] = True
    meta["authenticated_checkpoint"] = True
    meta["native_checkpoint_precision"] = native
    meta["loaded_native_precision"] = loaded
    meta["authenticated_snapshot"] = snap
    meta["attention_backend_compatibility"] = attention
    return adapter.model, meta


def _token_map(root: Path) -> dict[str, list[int]]:
    discovery = load_authenticated_discovery(root)
    return {
        str(record["record_id"]): list(map(int, tokens))
        for record, tokens in zip(
            discovery["records"], discovery["token_batches"], strict=True
        )
    }


def _write_monitor(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_checkpoint_recovery(checkpoint_dir: Path) -> dict[str, Any]:
    manifest_path = checkpoint_dir / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        raise PreflightError("checkpoint recovery requires a verified manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = []
    for chunk_id in manifest.get("chunks") or []:
        path = checkpoint_dir / f"chunk_{chunk_id}.json"
        if not path.is_file():
            raise PreflightError(f"checkpoint chunk missing: {chunk_id}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        digest = payload.get("sha256")
        body = {k: v for k, v in payload.items() if k != "sha256"}
        actual = hashlib.sha256(
            json.dumps(body, sort_keys=True, default=str).encode()
        ).hexdigest()
        if digest != actual:
            raise PreflightError(f"checkpoint hash mismatch: {chunk_id}")
        verified.append(chunk_id)
    return {"ok": True, "n_verified_chunks": len(verified), "chunks": verified}


def _write_hashed_checkpoint(
    checkpoint_dir: Path, *, chunk_id: str, payload: dict[str, Any]
) -> None:
    body = dict(payload)
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, default=str).encode()
    ).hexdigest()
    write_chunk_checkpoint(
        checkpoint_dir, chunk_id=chunk_id, payload={**body, "sha256": digest}
    )


def _resume_construction_gradients(
    checkpoint_dir: Path, policy: str, n_prompts: int
) -> list[np.ndarray]:
    gradients: list[np.ndarray] = []
    for index in range(n_prompts):
        payload = _read_json(
            checkpoint_dir / f"chunk_jacobian_{policy}_{index:04d}.json"
        )
        if payload is None or "gradient" not in payload:
            break
        gradients.append(np.asarray(payload["gradient"], dtype=np.float64))
    return gradients


def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    text = str(exc).lower()
    return (
        isinstance(exc, MemoryError)
        or "outofmemory" in name.lower()
        or "out of memory" in text
    )


def _policy_failure(policy: str, kind: str, exc: BaseException) -> dict[str, Any]:
    return {
        "ok": False,
        "policy": policy,
        "kind": kind,
        "error": {"type": type(exc).__name__, "message": str(exc)},
        "campaign_aborted": False,
    }


def _aggregate_policy_memory(stages: dict[str, Any]) -> dict[str, Any]:
    allocated = [
        float(row["peak_allocated_gib"])
        for row in stages.values()
        if row.get("peak_allocated_gib") is not None
    ]
    reserved = [
        float(row["peak_reserved_gib"])
        for row in stages.values()
        if row.get("peak_reserved_gib") is not None
    ]
    cuda = any(bool(row.get("cuda_available")) for row in stages.values())
    within = all(row.get("within_limit") is not False for row in stages.values())
    sample = next(iter(stages.values()), {})
    return {
        "ok": True,
        "cuda_available": cuda,
        "peak_allocated_gib": max(allocated) if allocated else None,
        "peak_reserved_gib": max(reserved) if reserved else None,
        "limit_gib": sample.get("limit_gib"),
        "within_limit": within if cuda else None,
        "stages": stages,
        "measured_throughout_construction_verification_and_calibration": set(stages)
        >= {"construction", "verification", "comparison", "calibration"},
    }


def _eligible_policies(
    comparison: dict[str, Any],
    *,
    successful: list[str],
    gradient_gate: dict[str, Any],
    doses_by_policy: dict[str, Any] | None = None,
) -> list[str]:
    baseline = set(comparison["baseline_equivalence"].get("eligible_policies") or [])
    memory = comparison.get("policy_peak_memory") or {}
    failed_gradient = set(gradient_gate.get("failed_policies") or [])
    eligible = []
    for policy in successful:
        if policy not in baseline or policy in failed_gradient:
            continue
        row = memory.get(policy) or {}
        if row.get("cuda_available") and row.get("within_limit") is False:
            continue
        stages = row.get("stages") or {}
        if any(
            stage.get("cuda_available") and stage.get("within_limit") is False
            for stage in stages.values()
        ):
            continue
        if doses_by_policy is not None:
            selected = doses_by_policy.get(policy) or {}
            if not selected.get("three_dose_selection_complete"):
                continue
        eligible.append(policy)
    return eligible


def run_calibration_worker(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    output = Path(payload.get("output_dir") or ".")
    try:
        return _run_calibration_worker(
            payload,
            fixture_model=fixture_model,
            require_paid_authorization=require_paid_authorization,
        )
    except Exception as exc:
        output.mkdir(parents=True, exist_ok=True)
        failure = {
            "ok": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "prospective_evaluation_executed": False,
            "t013_started": False,
            "sealed_test_accessed": False,
        }
        _write_monitor(output / "failures" / "worker_failure.json", failure)
        _write_monitor(
            output / "monitor.json",
            {"status": "failed", "error": failure["error"]},
        )
        raise


def _run_calibration_worker(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    if payload.get("stage") == "prospective_positive_control":
        refuse_prospective_evaluation()
    if require_paid_authorization and fixture_model is None:
        require_calibration_authorized()
    if payload.get("t013") or payload.get("sealed_test"):
        raise PreflightError("calibration worker refuses T013 and sealed-test access")
    root = Path(payload.get("root") or ".")
    output = Path(payload["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / "checkpoints"
    evidence_dir = output / "policy_evidence"
    resume = bool(payload.get("resume_authorized"))
    recovery = None
    if resume:
        recovery = _verify_checkpoint_recovery(checkpoint_dir)
    settings = apply_execution_settings()
    model, load_meta = load_calibration_model(payload, fixture_model=fixture_model)
    partitions = reserve_topic_aware_partitions(root)
    tokens = _token_map(root)
    target = int(payload.get("target_expert") or TARGET_EXPERT_ID)
    reset_peak_memory()
    if fixture_model is not None:
        vocab = int(model.cfg.vocab_size)
        construction_tokens = [
            [((index + offset) % max(vocab - 1, 1)) + 1 for offset in range(12)]
            for index in range(2)
        ]
        tokens = {
            rid: construction_tokens[index % 2]
            for index, rid in enumerate(
                partitions["construction_record_ids"]
                + partitions["calibration_record_ids"]
            )
        }
    construction_tokens = [
        tokens[rid] for rid in partitions["construction_record_ids"]
    ]
    if fixture_model is not None:
        construction_tokens = construction_tokens[:2]
    probes = [
        tokens[rid]
        for rid in partitions["calibration_record_ids"][:N_FINITE_DIFFERENCE_CHECKS]
    ]
    target_expert = 0 if fixture_model is not None else target
    if fixture_model is not None:
        probes = probes[:1]

    constructed_by_policy: dict[str, dict[str, Any]] = {}
    attention_reports: dict[str, Any] = {}
    policy_failures: dict[str, Any] = {}
    policy_runtime: dict[str, Any] = {}
    policy_stage_memory: dict[str, dict[str, Any]] = {}
    successful_policies: list[str] = []
    for policy in NUMERICAL_POLICIES:
        reset_peak_memory()
        synchronize_device()
        started = time.perf_counter()
        try:
            dtype_meta = apply_policy_dtype(model, policy)
            attention_reports[policy] = verify_attention_backend_compatibility(
                model, policy=policy
            )
            if attention_reports[policy].get("compatible") is False:
                raise PreflightError(
                    f"attention backend incompatible for policy {policy}"
                )
            resume_gradients = (
                _resume_construction_gradients(
                    checkpoint_dir, policy, len(construction_tokens)
                )
                if resume
                else []
            )

            def _on_prompt(
                index: int, row: dict[str, Any], *, _policy: str = policy
            ) -> None:
                _write_hashed_checkpoint(
                    checkpoint_dir,
                    chunk_id=f"jacobian_{_policy}_{index:04d}",
                    payload={
                        "index": index,
                        "policy": _policy,
                        "gradient": np.asarray(
                            row["gradient"], dtype=np.float64
                        ).tolist(),
                        "gradient_norm": row["gradient_norm"],
                        "parameters_frozen": True,
                    },
                )
                _write_monitor(
                    output / "monitor.json",
                    {
                        "stage": "jacobian_construction",
                        "policy": _policy,
                        "status": "running",
                        "completed_prompts": index + 1,
                        "n_prompts": len(construction_tokens),
                    },
                )

            constructed = construct_policy_direction(
                model,
                construction_tokens,
                policy=policy,
                target_expert=target_expert,
                resume_gradients=resume_gradients,
                on_prompt=_on_prompt,
            )
            constructed["dtype"] = dtype_meta
            constructed_by_policy[policy] = constructed
            policy_dir = evidence_dir / policy
            policy_dir.mkdir(parents=True, exist_ok=True)
            direction = np.asarray(constructed["direction"], dtype=np.float64)
            direction_path = policy_dir / "direction.json"
            direction_payload = {
                "policy": policy,
                "direction": direction.tolist(),
                "mean_gradient_norm": constructed["mean_gradient_norm"],
                "n_construction_prompts": constructed["n_construction_prompts"],
            }
            direction_path.write_text(
                json.dumps(direction_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            constructed["direction_sha256"] = _sha256_file(direction_path)
            successful_policies.append(policy)
        except Exception as exc:  # noqa: BLE001
            kind = "oom" if _is_oom(exc) else "compatibility"
            if "gradient" in str(exc).lower():
                kind = "gradient_verification"
            policy_failures[policy] = _policy_failure(policy, kind, exc)
            policy_dir = evidence_dir / policy
            policy_dir.mkdir(parents=True, exist_ok=True)
            (policy_dir / "failure.json").write_text(
                json.dumps(policy_failures[policy], indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        synchronize_device()
        construction_memory = measure_peak_memory()
        policy_stage_memory.setdefault(policy, {})["construction"] = construction_memory
        policy_runtime[policy] = {
            "policy": policy,
            "synchronized_runtime_seconds": float(time.perf_counter() - started),
            "peak_memory": construction_memory,
        }
    if not successful_policies:
        raise PreflightError("no numerical policy completed Jacobian construction")

    _write_hashed_checkpoint(
        checkpoint_dir,
        chunk_id="jacobian_construction",
        payload={
            "policies": {
                policy: {
                    "n_construction_prompts": row["n_construction_prompts"],
                    "mean_gradient_norm": row["mean_gradient_norm"],
                    "direction_sha256": row["direction_sha256"],
                    "n_resumed_prompts": row["n_resumed_prompts"],
                }
                for policy, row in constructed_by_policy.items()
            },
            "parameters_frozen": True,
        },
    )
    _write_monitor(
        output / "monitor.json",
        {"stage": "jacobian_construction", "status": "complete"},
    )

    verification_resume = _read_json(
        checkpoint_dir / "chunk_policy_gradient_verification.json"
    )
    if resume and verification_resume and verification_resume.get("rows"):
        verification = list(verification_resume["rows"])
        stored_memory = verification_resume.get("policy_stage_memory") or {}
        for policy, row in stored_memory.items():
            if row:
                policy_stage_memory.setdefault(policy, {})["verification"] = row
    else:
        verification = []
        for policy in list(successful_policies):
            reset_peak_memory()
            try:
                for probe in probes:
                    verification.append(
                        verify_policy_gradient(
                            model, probe, policy=policy, target_expert=target_expert
                        )
                    )
                policy_stage_memory.setdefault(policy, {})["verification"] = (
                    measure_peak_memory()
                )
            except Exception as exc:  # noqa: BLE001
                kind = "oom" if _is_oom(exc) else "gradient_verification"
                policy_failures[policy] = _policy_failure(policy, kind, exc)
                successful_policies = [
                    item for item in successful_policies if item != policy
                ]
                policy_stage_memory.setdefault(policy, {})["verification"] = (
                    measure_peak_memory()
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        _write_hashed_checkpoint(
            checkpoint_dir,
            chunk_id="policy_gradient_verification",
            payload={
                "n_checks": len(verification),
                "rows": verification,
                "policy_stage_memory": {
                    policy: (policy_stage_memory.get(policy) or {}).get("verification")
                    for policy in NUMERICAL_POLICIES
                },
            },
        )
    gradient_gate = isolate_gradient_verification(verification)
    for policy in list(gradient_gate.get("failed_policies") or []):
        policy_failures[policy] = {
            "ok": False,
            "policy": policy,
            "kind": "gradient_verification",
            "error": {
                "type": "PreflightError",
                "message": "gradient verification gate failed",
            },
            "campaign_aborted": False,
        }
        successful_policies = [item for item in successful_policies if item != policy]
    if not successful_policies:
        raise PreflightError("no numerical policy passed gradient verification")

    directions = {
        policy: np.asarray(row["direction"], dtype=np.float64)
        for policy, row in constructed_by_policy.items()
    }
    comparison_resume = _read_json(
        checkpoint_dir / "chunk_numerical_policy_comparison.json"
    )
    if resume and comparison_resume and comparison_resume.get("baseline_equivalence"):
        if comparison_resume.get("reference_policy") not in (None, "bf16_incumbent"):
            raise PreflightError(
                "BF16 FlashAttention incumbent is the original equivalence reference"
            )
        comparison = {
            "baseline_equivalence": comparison_resume["baseline_equivalence"],
            "peak_memory": comparison_resume["peak_memory"],
            "policy_peak_memory": comparison_resume.get("policy_peak_memory") or {},
            "policies": comparison_resume.get("policies") or {},
            "reference_policy": "bf16_incumbent",
        }
    else:
        if "bf16_incumbent" not in successful_policies:
            raise PreflightError(
                "BF16 FlashAttention incumbent is required as the equivalence reference"
            )
        reference = "bf16_incumbent"
        comparison = compare_numerical_policies(
            model,
            probes,
            directions[reference],
            dose=0.60,
            pretrained=fixture_model is None,
            doses=None if fixture_model is None else (0.60,),
            directions=directions,
            policies=tuple(successful_policies),
            reference_policy=reference,
        )
        _write_hashed_checkpoint(
            checkpoint_dir,
            chunk_id="numerical_policy_comparison",
            payload={
                "baseline_equivalence": comparison["baseline_equivalence"],
                "peak_memory": comparison["peak_memory"],
                "policy_peak_memory": comparison.get("policy_peak_memory") or {},
                "policies": comparison["policies"],
                "reference_policy": comparison.get("reference_policy"),
            },
        )
    for policy, failure in (comparison.get("failed_policies") or {}).items():
        policy_failures[policy] = {
            **failure,
            "kind": (
                "oom"
                if "memory" in str(failure.get("error", {})).lower()
                else "compatibility"
            ),
        }
        successful_policies = [
            item for item in successful_policies if item != policy
        ]
    for policy, row in (comparison.get("policy_peak_memory") or {}).items():
        if isinstance(row, dict) and "stages" not in row:
            policy_stage_memory.setdefault(policy, {})["comparison"] = row
        elif isinstance(row, dict):
            for stage, measured in (row.get("stages") or {}).items():
                policy_stage_memory.setdefault(policy, {})[stage] = measured
    aggregated_memory = {
        policy: _aggregate_policy_memory(stages)
        for policy, stages in policy_stage_memory.items()
    }
    comparison["policy_peak_memory"] = aggregated_memory
    baseline_eligible = _eligible_policies(
        comparison,
        successful=successful_policies,
        gradient_gate=gradient_gate,
    )
    for policy in NUMERICAL_POLICIES:
        policy_dir = evidence_dir / policy
        policy_dir.mkdir(parents=True, exist_ok=True)
        (policy_dir / "gradient_verification.json").write_text(
            json.dumps(
                [row for row in verification if row["policy"] == policy],
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        runtime = (comparison.get("policies") or {}).get(policy) or {}
        memory = aggregated_memory.get(policy) or (
            policy_runtime.get(policy) or {}
        ).get("peak_memory")
        (policy_dir / "runtime_and_memory.json").write_text(
            json.dumps(
                {
                    "policy": policy,
                    "mean_runtime_seconds": runtime.get("mean_runtime_seconds"),
                    "synchronized_runtime_seconds": (
                        policy_runtime.get(policy) or {}
                    ).get("synchronized_runtime_seconds"),
                    "peak_memory": memory,
                    "eligible_on_baseline_equivalence": policy in baseline_eligible,
                    "dtype": (constructed_by_policy.get(policy) or {}).get("dtype"),
                    "failure": policy_failures.get(policy),
                    "attention_backend_compatibility": attention_reports.get(policy),
                    "baseline_equivalence": (
                        comparison["baseline_equivalence"].get("policies") or {}
                    ).get(policy),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    discovery = load_authenticated_discovery(root)
    features = np.asarray(discovery["features_by_iter"][0], dtype=np.float64)
    cal_ids = partitions["calibration_record_ids"]
    if fixture_model is not None:
        cal_ids = cal_ids[:2]
        n_controls = 4
    else:
        n_controls = 32
    doses_by_policy: dict[str, Any] = {}
    for policy in list(baseline_eligible):
        reset_peak_memory()
        try:
            apply_policy_dtype(model, policy)
        except Exception as exc:  # noqa: BLE001
            policy_failures[policy] = _policy_failure(
                policy, "oom" if _is_oom(exc) else "compatibility", exc
            )
            continue
        if fixture_model is not None:
            rng = np.random.Generator(np.random.PCG64(0))
            states = [
                rng.normal(size=int(model.cfg.model_dim)) * 10.0 for _ in cal_ids
            ]
            sd = 10.0
        else:
            states = []
            device = next(model.parameters()).device
            for rid in cal_ids:
                carried_ckpt = _read_json(
                    checkpoint_dir / f"chunk_carried_{policy}_{rid}.json"
                )
                if resume and carried_ckpt and carried_ckpt.get("state"):
                    states.append(np.asarray(carried_ckpt["state"], dtype=np.float64))
                    continue
                tok = _token_batch(tokens[rid], device)
                carried, _, _ = _run_to_intervention_site(model, tok)
                pos = int(tok.shape[1] - 1)
                state = carried[0, pos, :].detach().float().cpu().numpy()
                states.append(state)
                _write_hashed_checkpoint(
                    checkpoint_dir,
                    chunk_id=f"carried_{policy}_{rid}",
                    payload={
                        "record_id": rid,
                        "policy": policy,
                        "norm": float(np.linalg.norm(state)),
                        "state": np.asarray(state, dtype=np.float64).tolist(),
                    },
                )
            require_calibration_states(states, N_CALIBRATION_PROMPTS)
            direction = directions[policy]
            sd = float(
                (features @ (direction / np.linalg.norm(direction))).std(ddof=1)
            )
        try:
            doses_by_policy[policy] = select_prospective_doses(
                states,
                directions[policy],
                policy=policy,
                discovery_sd=sd,
                n_controls=n_controls,
            )
        except Exception as exc:  # noqa: BLE001
            policy_failures[policy] = _policy_failure(
                policy, "oom" if _is_oom(exc) else "compatibility", exc
            )
            policy_stage_memory.setdefault(policy, {})["calibration"] = (
                measure_peak_memory()
            )
            continue
        policy_stage_memory.setdefault(policy, {})["calibration"] = (
            measure_peak_memory()
        )
        aggregated_memory[policy] = _aggregate_policy_memory(
            policy_stage_memory.get(policy) or {}
        )
        comparison["policy_peak_memory"] = aggregated_memory
        policy_dir = evidence_dir / policy
        policy_dir.mkdir(parents=True, exist_ok=True)
        (policy_dir / "fidelity.json").write_text(
            json.dumps(doses_by_policy[policy], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    aggregated_memory = {
        policy: _aggregate_policy_memory(stages)
        for policy, stages in policy_stage_memory.items()
    }
    comparison["policy_peak_memory"] = aggregated_memory
    for policy in NUMERICAL_POLICIES:
        runtime_path = evidence_dir / policy / "runtime_and_memory.json"
        if runtime_path.is_file():
            payload = json.loads(runtime_path.read_text(encoding="utf-8"))
            payload["peak_memory"] = aggregated_memory.get(policy)
            runtime_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    eligible = _eligible_policies(
        comparison,
        successful=successful_policies,
        gradient_gate=gradient_gate,
        doses_by_policy=doses_by_policy,
    )
    if not eligible:
        raise PreflightError(
            "no numerical policy met the calibration eligibility gates"
        )
    _write_hashed_checkpoint(
        checkpoint_dir,
        chunk_id="magnitude_calibration",
        payload={
            "eligible_policies": eligible,
            "selected_doses": {
                policy: doses_by_policy[policy]["selected_doses"]
                for policy in eligible
            },
        },
    )
    memory = measure_peak_memory()
    evidence_hashes = {
        str(path.relative_to(output)): _sha256_file(path)
        for path in sorted(evidence_dir.rglob("*"))
        if path.is_file()
    }
    (output / "evidence_hashes.json").write_text(
        json.dumps(evidence_hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result = {
        "ok": True,
        "stages_completed": list(CALIBRATION_STAGES),
        "prospective_evaluation_executed": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "load_meta": load_meta,
        "execution_settings": settings,
        "parameters_frozen": True,
        "eligible_policies": eligible,
        "jacobian": {
            policy: {
                "n_construction_prompts": row["n_construction_prompts"],
                "mean_gradient_norm": row["mean_gradient_norm"],
                "policy": policy,
                "n_resumed_prompts": row["n_resumed_prompts"],
                "direction_sha256": row["direction_sha256"],
                "dtype": row["dtype"],
            }
            for policy, row in constructed_by_policy.items()
        },
        "verification": verification,
        "gradient_gate": gradient_gate,
        "policy_failures": policy_failures,
        "policy_runtime": policy_runtime,
        "comparison": {
            "baseline_equivalence": comparison["baseline_equivalence"],
            "peak_memory": memory,
            "comparison_peak_memory": comparison["peak_memory"],
            "policy_peak_memory": aggregated_memory,
            "policies": comparison.get("policies") or {},
            "reference_policy": comparison.get("reference_policy"),
        },
        "dose_selection": doses_by_policy,
        "pretrained": bool(load_meta.get("pretrained")),
        "resume_authorized": resume,
        "checkpoint_recovery": recovery,
        "evidence_hashes": evidence_hashes,
        "hardcoded_bf16_direction": False,
        "attention_backend_compatibility": attention_reports,
        "native_checkpoint_precision": load_meta.get("native_checkpoint_precision"),
    }
    _write_monitor(output / "result.json", result)
    _write_monitor(
        output / "monitor.json",
        {"stage": "magnitude_calibration", "status": "complete"},
    )
    return result
