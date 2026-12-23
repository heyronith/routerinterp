"""Production calibration worker. Pretrained Path-C load; evaluation locked."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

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
    verify_policy_gradient,
)
from routerinterp.representations.ipr03_calibration.numerical import (
    apply_execution_settings,
    apply_policy_dtype,
    freeze_model_parameters,
    measure_peak_memory,
    reset_peak_memory,
)
from routerinterp.representations.ipr03_calibration.partitions import (
    reserve_topic_aware_partitions,
)
from routerinterp.representations.ipr03_calibration.spec import (
    CALIBRATION_STAGES,
    N_CALIBRATION_PROMPTS,
    N_FINITE_DIFFERENCE_CHECKS,
    NUMERICAL_POLICIES,
    POLICY_COMPARISON_DOSES,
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
        return fixture_model, {"fixture": True, "pretrained": False}
    model_path = payload.get("model_path")
    if not model_path:
        raise PreflightError("pretrained calibration requires model_path")
    adapter = load_verified_path_c_engineering_model(str(model_path))
    freeze_model_parameters(adapter.model)
    meta = dict(adapter.load_meta)
    meta["pretrained"] = True
    meta["authenticated_checkpoint"] = True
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


def _resume_construction_gradients(
    checkpoint_dir: Path, n_prompts: int
) -> list[np.ndarray]:
    gradients: list[np.ndarray] = []
    for index in range(n_prompts):
        payload = _read_json(checkpoint_dir / f"chunk_jacobian_{index:04d}.json")
        if payload is None or "gradient" not in payload:
            break
        gradients.append(np.asarray(payload["gradient"], dtype=np.float64))
    return gradients


def run_calibration_worker(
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
    resume = bool(payload.get("resume_authorized"))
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
    resume_gradients = (
        _resume_construction_gradients(checkpoint_dir, len(construction_tokens))
        if resume
        else []
    )

    def _on_prompt(index: int, row: dict[str, Any]) -> None:
        write_chunk_checkpoint(
            checkpoint_dir,
            chunk_id=f"jacobian_{index:04d}",
            payload={
                "index": index,
                "gradient": np.asarray(row["gradient"], dtype=np.float64).tolist(),
                "gradient_norm": row["gradient_norm"],
                "parameters_frozen": True,
            },
        )
        _write_monitor(
            output / "monitor.json",
            {
                "stage": "jacobian_construction",
                "status": "running",
                "completed_prompts": index + 1,
                "n_prompts": len(construction_tokens),
            },
        )

    constructed = construct_policy_direction(
        model,
        construction_tokens,
        policy="bf16_incumbent",
        target_expert=0 if fixture_model is not None else target,
        resume_gradients=resume_gradients,
        on_prompt=_on_prompt,
    )
    write_chunk_checkpoint(
        checkpoint_dir,
        chunk_id="jacobian_construction",
        payload={
            "n_construction_prompts": constructed["n_construction_prompts"],
            "mean_gradient_norm": constructed["mean_gradient_norm"],
            "parameters_frozen": True,
            "n_resumed_prompts": constructed["n_resumed_prompts"],
        },
    )
    _write_monitor(
        output / "monitor.json",
        {"stage": "jacobian_construction", "status": "complete"},
    )
    probes = [
        tokens[rid]
        for rid in partitions["calibration_record_ids"][:N_FINITE_DIFFERENCE_CHECKS]
    ]
    if fixture_model is not None:
        probes = probes[:1]
        policies = NUMERICAL_POLICIES
        target_expert = 0
    else:
        policies = NUMERICAL_POLICIES
        target_expert = target
    verification_resume = _read_json(
        checkpoint_dir / "chunk_policy_gradient_verification.json"
    )
    if resume and verification_resume and verification_resume.get("rows"):
        verification = list(verification_resume["rows"])
    else:
        verification = [
            verify_policy_gradient(
                model, probe, policy=policy, target_expert=target_expert
            )
            for probe in probes
            for policy in policies
        ]
        write_chunk_checkpoint(
            checkpoint_dir,
            chunk_id="policy_gradient_verification",
            payload={"n_checks": len(verification), "rows": verification},
        )
    comparison_resume = _read_json(
        checkpoint_dir / "chunk_numerical_policy_comparison.json"
    )
    if resume and comparison_resume and comparison_resume.get("baseline_equivalence"):
        comparison = {
            "baseline_equivalence": comparison_resume["baseline_equivalence"],
            "peak_memory": comparison_resume["peak_memory"],
            "policies": comparison_resume.get("policies") or {},
        }
    else:
        comparison = compare_numerical_policies(
            model,
            probes,
            constructed["direction"],
            dose=0.60,
            pretrained=fixture_model is None,
            doses=None if fixture_model is not None else POLICY_COMPARISON_DOSES,
        )
        write_chunk_checkpoint(
            checkpoint_dir,
            chunk_id="numerical_policy_comparison",
            payload={
                "baseline_equivalence": comparison["baseline_equivalence"],
                "peak_memory": comparison["peak_memory"],
                "policies": comparison["policies"],
            },
        )
    discovery = load_authenticated_discovery(root)
    features = np.asarray(discovery["features_by_iter"][0], dtype=np.float64)
    cal_ids = partitions["calibration_record_ids"]
    if fixture_model is not None:
        cal_ids = cal_ids[:2]
        rng = np.random.Generator(np.random.PCG64(0))
        states = [rng.normal(size=int(model.cfg.model_dim)) for _ in cal_ids]
        sd = 1.0
        n_controls = 4
    else:
        apply_policy_dtype(model, "bf16_incumbent")
        states = []
        device = next(model.parameters()).device
        for rid in cal_ids:
            carried_ckpt = _read_json(checkpoint_dir / f"chunk_carried_{rid}.json")
            if resume and carried_ckpt and carried_ckpt.get("state"):
                states.append(np.asarray(carried_ckpt["state"], dtype=np.float64))
                continue
            tok = _token_batch(tokens[rid], device)
            carried, _, _ = _run_to_intervention_site(model, tok)
            pos = int(tok.shape[1] - 1)
            state = carried[0, pos, :].detach().float().cpu().numpy()
            states.append(state)
            write_chunk_checkpoint(
                checkpoint_dir,
                chunk_id=f"carried_{rid}",
                payload={
                    "record_id": rid,
                    "norm": float(np.linalg.norm(state)),
                    "state": np.asarray(state, dtype=np.float64).tolist(),
                },
            )
        require_calibration_states(states, N_CALIBRATION_PROMPTS)
        direction = np.asarray(constructed["direction"], dtype=np.float64)
        sd = float((features @ (direction / np.linalg.norm(direction))).std(ddof=1))
        n_controls = 32
    doses = select_prospective_doses(
        states,
        constructed["direction"],
        policy="bf16_incumbent",
        discovery_sd=sd,
        n_controls=n_controls,
    )
    write_chunk_checkpoint(
        checkpoint_dir,
        chunk_id="magnitude_calibration",
        payload={"selected_doses": doses["selected_doses"]},
    )
    memory = measure_peak_memory()
    result = {
        "ok": True,
        "stages_completed": list(CALIBRATION_STAGES),
        "prospective_evaluation_executed": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "load_meta": load_meta,
        "execution_settings": settings,
        "parameters_frozen": True,
        "jacobian": {
            "n_construction_prompts": constructed["n_construction_prompts"],
            "mean_gradient_norm": constructed["mean_gradient_norm"],
            "policy": constructed["policy"],
            "n_resumed_prompts": constructed["n_resumed_prompts"],
        },
        "verification": verification,
        "comparison": {
            "baseline_equivalence": comparison["baseline_equivalence"],
            "peak_memory": memory,
            "comparison_peak_memory": comparison["peak_memory"],
        },
        "dose_selection": doses,
        "pretrained": bool(load_meta.get("pretrained")),
        "resume_authorized": resume,
    }
    _write_monitor(output / "result.json", result)
    _write_monitor(
        output / "monitor.json",
        {"stage": "magnitude_calibration", "status": "complete"},
    )
    return result
