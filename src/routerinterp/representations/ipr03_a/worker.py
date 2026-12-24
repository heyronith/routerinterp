"""CPU and Path-C workers for the exploratory pilot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.authorization import (
    refuse_paid_execution,
    refuse_sealed_test,
    require_paid_authorized,
)
from routerinterp.representations.ipr03_a.directions import (
    require_production_directions,
)
from routerinterp.representations.ipr03_a.execution import run_prompt_pack
from routerinterp.representations.ipr03_a.identity import require_canonical_invocation
from routerinterp.representations.ipr03_a.packaging import (
    verify_isolated_replica,
    verify_production_package,
)
from routerinterp.representations.ipr03_a.prompts import authenticate_validation_prompts
from routerinterp.representations.ipr03_a.spec import (
    ATTENTION_BACKEND,
    EVALUATION_STAGE,
    EXPECTED_DISCOVERY_SD,
    N_PROMPTS,
    N_PROMPTS_PER_INVOCATION,
    PAID_EXECUTION_AUTHORIZED,
    PRODUCTION_LOOP_TIMES,
    SEALED_TEST_ACCESSED,
)
from routerinterp.representations.ipr03_a.tokenize import tokenize_pilot_prompt
from routerinterp.representations.ipr03_calibration.numerical import (
    apply_execution_settings,
    freeze_model_parameters,
    measure_peak_memory,
)
from routerinterp.representations.ipr03_r1.infrastructure import (
    write_chunk_checkpoint,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    load_verified_path_c_engineering_model,
)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_cfg(model: Any) -> Any:
    huginn = model.model if hasattr(model, "model") else model
    return huginn.cfg


def persist_prompt_measurements(
    output: Path,
    archived: list[dict[str, Any]],
    *,
    complete: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "ok": complete,
        "stage": EVALUATION_STAGE,
        "n_prompts": len(archived),
        "prompts": archived,
        "partial": not complete,
        "raw_measurements_preserved": bool(archived),
        "scientific_gate_validated": False,
        "sealed_test_accessed": False,
        "t013_started": False,
        "paid_execution_authorized": False,
    }
    if extra:
        payload.update(extra)
    prompts_dir = output / "prompts"
    for record in archived:
        _write(prompts_dir / f"{record['record_id']}.json", record)
    _write(output / "raw_measurements.json", payload)
    return payload


def run_cpu_fixture_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute the A–D pathway on a CPU fixture. Never contacts Modal."""
    if payload.get("sealed_test") or SEALED_TEST_ACCESSED:
        refuse_sealed_test()
    if payload.get("paid"):
        refuse_paid_execution()
    model = payload.get("model")
    tokens = payload.get("tokens")
    directions = payload.get("directions")
    if model is None or tokens is None or directions is None:
        raise PreflightError(
            "CPU fixture worker requires model, tokens and directions"
        )
    replica = verify_isolated_replica(
        Path(payload["root"]) if payload.get("root") else None
    )
    result = run_prompt_pack(
        model,
        tokens,
        directions,
        dose=float(payload.get("dose") or 0.25),
        fixture=True,
        max_signed_packs=payload.get("max_signed_packs"),
    )
    result["replica"] = {
        "ok": replica["ok"],
        "n_required_files": replica["n_required_files"],
        "executed_dependency_loading": replica["executed_dependency_loading"],
    }
    result["paid_execution_authorized"] = False
    result["contacted_modal"] = False
    return result


def _refuse_fixture_privileges(payload: dict[str, Any]) -> None:
    if (
        payload.get("allow_test_fixture_loader")
        or "model_factory" in payload
        or payload.get("fixture_model") is not None
        or payload.get("fixture") is True
    ):
        raise PreflightError(
            "production Path-C worker refuses fixture privileges in the payload"
        )


def load_path_c_model(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    _refuse_fixture_privileges(payload)
    if fixture_model is not None:
        freeze_model_parameters(
            fixture_model.model if hasattr(fixture_model, "model") else fixture_model
        )
        return fixture_model, {"ok": True, "fixture": True}
    model_path = payload.get("model_path")
    if not model_path:
        raise PreflightError("pretrained path requires model_path")
    adapter = load_verified_path_c_engineering_model(str(model_path))
    freeze_model_parameters(adapter.model)
    if int(adapter.model.cfg.loop_times) != PRODUCTION_LOOP_TIMES:
        raise PreflightError("pretrained Path-C recurrent depth is not 8")
    meta = dict(adapter.load_meta)
    path_c = dict(meta.get("path_c") or {})
    flash = dict(path_c.get("flash_backend") or {})
    backend = str(
        flash.get("backend")
        or path_c.get("attention_backend")
        or ATTENTION_BACKEND
    )
    if backend not in {ATTENTION_BACKEND, "flash", "sdpa_flash"}:
        raise PreflightError("exploratory pilot requires BF16 FlashAttention")
    return adapter, meta


def _tokenize_authenticated_prompts(
    prompts: list[dict[str, Any]],
    *,
    model_path: str,
    model: Any,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    from routerinterp.representations.job import load_pinned_checkpoint_tokenizer
    from routerinterp.representations.t011_r2.t010_reuse import (
        resolve_model_artifact_dir,
    )

    artifact = resolve_model_artifact_dir(model_path)
    tokenizer = load_pinned_checkpoint_tokenizer(artifact)
    max_positions = int(_model_cfg(model).max_positions)
    batches = []
    records = []
    for row in prompts:
        tokenized = tokenize_pilot_prompt(
            row["text"],
            tokenizer,
            max_positions=max_positions,
            pretrained=True,
        )
        batches.append(list(tokenized["token_ids"]))
        records.append(tokenized)
    return batches, records


def run_path_c_worker(
    payload: dict[str, Any],
    *,
    require_paid_authorization: bool = True,
    fixture_model: Any | None = None,
) -> dict[str, Any]:
    """Production Path-C worker. Requires paid authorization and env locks."""
    if payload.get("sealed_test") or SEALED_TEST_ACCESSED:
        refuse_sealed_test()
    if payload.get("t013") and fixture_model is None:
        raise PreflightError("exploratory worker refuses T013 confirmatory claims")
    if fixture_model is None:
        if require_paid_authorization or not PAID_EXECUTION_AUTHORIZED:
            require_paid_authorized()
    elif require_paid_authorization:
        refuse_paid_execution()
    _refuse_fixture_privileges(payload)
    output = Path(payload.get("output_dir") or ".")
    output.mkdir(parents=True, exist_ok=True)
    root = Path(payload.get("root") or ".")
    settings = None
    fixture = fixture_model is not None
    invocation = None
    if not fixture:
        verify_production_package(root)
        invocation = require_canonical_invocation(payload)
        directions = require_production_directions(payload, root=root)
        prompts = authenticate_validation_prompts(payload, root=root)
        start = int(invocation["prompt_start"])
        count = int(invocation["prompt_count"])
        selected = prompts[start : start + count]
        if len(selected) != count:
            raise PreflightError(
                "production invocation selected the wrong prompt count"
            )
        prompt_rows = selected
        dose = EXPECTED_DISCOVERY_SD
        model, load_meta = load_path_c_model(payload, fixture_model=None)
        settings = apply_execution_settings()
        token_batches, token_records = _tokenize_authenticated_prompts(
            selected, model_path=str(payload["model_path"]), model=model
        )
    else:
        model, load_meta = load_path_c_model(payload, fixture_model=fixture_model)
        directions = payload.get("directions")
        if directions is None:
            raise PreflightError("fixture Path-C worker requires directions")
        tokens = payload.get("token_batches") or payload.get("tokens")
        if tokens is None:
            raise PreflightError("fixture Path-C worker requires token_batches")
        if tokens and not isinstance(tokens[0], (list, tuple)):
            token_batches = [list(map(int, tokens))]
        else:
            token_batches = [list(map(int, batch)) for batch in tokens]
        token_records = [
            {
                "token_ids": batch,
                "n_tokens": len(batch),
                "last_token_index": len(batch) - 1,
                "token_policy": "last_story_token",
            }
            for batch in token_batches
        ]
        prompt_rows = [
            {
                "record_id": f"fixture-{index}",
                "topic": f"fixture-{index}",
                "text_sha256": None,
            }
            for index in range(len(token_batches))
        ]
        dose = float(payload.get("dose") or 0.25)
    archived: list[dict[str, Any]] = []
    n_forwards = 0
    try:
        for index, (row, tokens, token_meta) in enumerate(
            zip(prompt_rows, token_batches, token_records, strict=True)
        ):
            packed = run_prompt_pack(
                model,
                tokens,
                directions,
                dose=dose,
                fixture=fixture,
                root=root,
                max_signed_packs=payload.get("max_signed_packs") if fixture else None,
            )
            n_forwards += int(packed["n_forwards"])
            record = {
                "record_id": row["record_id"],
                "topic": row["topic"],
                "text_sha256": row.get("text_sha256"),
                "tokenization": token_meta,
                **packed,
            }
            archived.append(record)
            persist_prompt_measurements(
                output,
                archived,
                complete=False,
                extra={
                    "n_forwards": n_forwards,
                    "invocation_id": payload.get("invocation_id"),
                    "git_commit_sha": payload.get("git_commit_sha"),
                },
            )
            write_chunk_checkpoint(
                output / "checkpoints",
                chunk_id=f"prompt_{index:04d}",
                payload={
                    "record_id": row["record_id"],
                    "n_forwards": packed["n_forwards"],
                    "cached_A": packed["cached_A"],
                    "prompt_path": f"prompts/{row['record_id']}.json",
                    "n_packs": len(packed["packs"]),
                    "raw_measurements_preserved": True,
                },
            )
    except Exception as exc:
        partial = persist_prompt_measurements(
            output,
            archived,
            complete=False,
            extra={
                "n_forwards": n_forwards,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )
        failure = {
            "ok": False,
            "stage": EVALUATION_STAGE,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "n_prompts_preserved": len(archived),
            "raw_measurements_preserved": bool(archived),
            "partial": True,
            "scientific_gate_validated": False,
            "sealed_test_accessed": False,
            "t013_started": False,
        }
        _write(output / "result.json", failure)
        _write(output / "worker_failure.json", failure)
        _write(output / "raw_measurements.json", {**partial, **failure})
        _write(output / "monitor.json", {"stage": EVALUATION_STAGE, "status": "failed"})
        raise
    result = {
        "ok": True,
        "stage": EVALUATION_STAGE,
        "n_prompts": len(archived),
        "n_forwards": n_forwards,
        "loop_times": (
            PRODUCTION_LOOP_TIMES if not fixture else archived[0]["loop_times"]
        ),
        "readout_iteration": 2,
        "readout_method": (
            "cpu_fixture_state_mean" if fixture else "t011_l2_logistic_regression"
        ),
        "pretrained": not fixture,
        "fixture": fixture,
        "prompts": archived,
        "load_meta": load_meta,
        "execution_settings": settings,
        "peak_memory": measure_peak_memory() if not fixture else None,
        "invocation": invocation,
        "git_commit_sha": payload.get("git_commit_sha"),
        "raw_measurements_preserved": True,
        "partial": False,
        "scientific_gate_validated": False,
        "sealed_test_accessed": False,
        "t013_started": False,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "contacted_modal": False,
    }
    persist_prompt_measurements(output, archived, complete=True, extra=result)
    _write(output / "result.json", result)
    if not fixture and len(archived) not in {N_PROMPTS_PER_INVOCATION, N_PROMPTS}:
        raise PreflightError("production worker archived an unexpected prompt count")
    result["scientific_gate_validated"] = True
    _write(output / "result.json", result)
    hashes = {
        "raw_measurements.json": _sha256(output / "raw_measurements.json"),
        "result.json": _sha256(output / "result.json"),
    }
    for record in archived:
        hashes[f"prompts/{record['record_id']}.json"] = _sha256(
            output / "prompts" / f"{record['record_id']}.json"
        )
    _write(output / "evidence_hashes.json", hashes)
    _write(
        output / "monitor.json",
        {"stage": EVALUATION_STAGE, "status": "complete"},
    )
    return result
