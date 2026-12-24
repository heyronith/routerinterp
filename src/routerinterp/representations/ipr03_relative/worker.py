"""Relative-dose P2-F1/P2-F2 worker. Paid execution remains locked."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_calibration.numerical import (
    apply_execution_settings,
    freeze_model_parameters,
    measure_peak_memory,
)
from routerinterp.representations.ipr03_prospective.preflight import state_sha256
from routerinterp.representations.ipr03_r1.infrastructure import (
    write_chunk_checkpoint,
)
from routerinterp.representations.ipr03_r1.spec import P2F1_MIN_PROMPTS
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_r4.engineering_model import (
    load_verified_path_c_engineering_model,
)
from routerinterp.representations.ipr03_relative.authorization import (
    require_relative_authorized,
)
from routerinterp.representations.ipr03_relative.campaign import (
    run_relative_p2_campaign,
)
from routerinterp.representations.ipr03_relative.freeze import (
    freeze_calibrated_direction,
    require_relative_doses,
)
from routerinterp.representations.ipr03_relative.partitions import (
    load_frozen_partitions,
)
from routerinterp.representations.ipr03_relative.preflight import (
    evaluate_numerical_preflight,
)
from routerinterp.representations.ipr03_relative.spec import (
    ABCD_CONDITIONS,
    ATTENTION_BACKEND,
    CONTROL_SEED,
    EVALUATION_STAGE,
    FROZEN_DIRECTION_SHA256,
    N_ISOTROPIC_CONTROLS,
    N_PREFLIGHT_PERTURBATIONS,
    N_PROMPTS_PER_INVOCATION,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    NUMERICAL_POLICY,
    PREFLIGHT_STAGE,
    RELATIVE_DOSES,
    TARGET_EXPERT_ID,
)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_evaluation_model(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    if payload.get("allow_test_fixture_loader") or "model_factory" in payload:
        raise PreflightError(
            "production relative-dose worker refuses fixture privileges in the payload"
        )
    if fixture_model is not None:
        freeze_model_parameters(fixture_model)
        return fixture_model, {"ok": True, "fixture": True}
    model_path = payload.get("model_path")
    if not model_path:
        raise PreflightError("pretrained path requires model_path")
    adapter = load_verified_path_c_engineering_model(str(model_path))
    freeze_model_parameters(adapter.model)
    adapter.target_expert = TARGET_EXPERT_ID
    meta = dict(adapter.load_meta)
    path_c = dict(meta.get("path_c") or {})
    flash = dict(path_c.get("flash_backend") or {})
    backend = str(
        flash.get("backend")
        or path_c.get("attention_backend")
        or ATTENTION_BACKEND
    )
    if backend not in {ATTENTION_BACKEND, "flash", "sdpa_flash"}:
        raise PreflightError("relative-dose evaluation requires BF16 FlashAttention")
    return adapter, meta


def _evaluation_inputs(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None,
) -> tuple[list[str], list[list[int]]]:
    if fixture_model is not None:
        tokens = payload.get("token_batches")
        if not tokens:
            raise PreflightError("fixture evaluation requires token_batches")
        start = int(payload.get("prompt_start") or 0)
        ids = [f"fixture-{start + i}" for i in range(len(tokens))]
        return ids, [list(map(int, batch)) for batch in tokens]
    root = Path(payload.get("root") or ".")
    partitions = load_frozen_partitions(root)
    record_ids = list(partitions["evaluation_record_ids"])
    start = int(payload.get("prompt_start") or 0)
    count = int(payload.get("prompt_count") or N_PROMPTS_PER_INVOCATION)
    selected = record_ids[start : start + count]
    if not selected:
        raise PreflightError("relative-dose invocation selected no evaluation prompts")
    discovery = load_authenticated_discovery(root)
    by_id = {
        str(record["record_id"]): i
        for i, record in enumerate(discovery["records"])
    }
    tokens = [
        list(map(int, discovery["token_batches"][by_id[rid]]))
        for rid in selected
    ]
    return selected, tokens


def validate_evaluation_result(
    result: dict[str, Any],
    *,
    n_prompts: int,
    fixture: bool,
) -> dict[str, Any]:
    failures: list[str] = []
    p2f1 = result.get("p2f1") or {}
    rows = list(p2f1.get("doses") or [])
    if [float(row["dose"]) for row in rows] != [float(x) for x in RELATIVE_DOSES]:
        failures.append("relative-dose grid differs from the frozen relative doses")
    if int(p2f1.get("n_prompts") or 0) != int(n_prompts):
        failures.append("relative-dose prompt count is incomplete")
    if int(p2f1.get("n_isotropic_controls") or 0) != N_ISOTROPIC_CONTROLS:
        failures.append("relative-dose isotropic control count differs from 32")
    for row in rows:
        treatment = list(row.get("prompt_archive") or [])
        controls = list(row.get("control_archive") or [])
        if len(treatment) != n_prompts:
            failures.append(f"relative dose {row['dose']} lacks treatment archives")
        if len(controls) != n_prompts * N_ISOTROPIC_CONTROLS:
            failures.append(
                f"relative dose {row['dose']} lacks isotropic control archives"
            )
        for item in treatment + controls:
            if list(item.get("conditions") or []) != list(ABCD_CONDITIONS):
                failures.append("A-D conditions are incomplete in an archive")
            if set(item.get("expert_mass") or {}) != set(ABCD_CONDITIONS):
                failures.append("A-D expert masses are incomplete in an archive")
            reproduction = item.get("routing_reproduction")
            if not fixture and (
                reproduction is None or not bool(reproduction.get("ok"))
            ):
                failures.append("A-D routing reproduction failed")
        if not all(
            bool(item.get("accepted_dose"))
            for item in row.get("prompt_realizations") or []
        ):
            failures.append("P2-F2 rejected a relative-dose treatment realization")
        if row.get("rejected_realizations"):
            failures.append("P2-F2 rejected a relative-dose realization")
        if not all(
            bool((item.get("realized") or {}).get("accepted_dose"))
            for item in controls
        ):
            failures.append("P2-F2 rejected a relative-dose isotropic realization")
        if not row.get("control_matching_complete"):
            failures.append("isotropic controls were not realized-norm matched")
        paired = row.get("paired_prompt_comparison") or {}
        if int(paired.get("n_prompts") or 0) != n_prompts:
            failures.append("paired prompt inference is incomplete")
    if not fixture and result.get("direction_file_sha256") != FROZEN_DIRECTION_SHA256:
        failures.append("relative-dose result is not bound to the frozen direction")
    if not fixture and int(n_prompts) != N_PROMPTS_PER_INVOCATION:
        failures.append("relative-dose GPU invocation must use the frozen chunk size")
    if result.get("preflight_authenticated") is not True:
        failures.append("evaluation lacks authenticated numerical preflight")
    if result.get("carried_state_consistent") is not True:
        failures.append("evaluation carried states differ from preflight")
    unique_failures = list(dict.fromkeys(failures))
    return {
        "ok": not unique_failures,
        "n_prompts": n_prompts,
        "n_doses": len(rows),
        "chunk_only": int(n_prompts) != N_PROSPECTIVE_EVALUATION_PROMPTS,
        "failures": unique_failures,
        "validated_after_raw_write": True,
    }


def _authenticated_preflight_hashes(
    payload: dict[str, Any],
    *,
    fixture: bool,
    record_ids: list[str],
) -> dict[str, str] | None:
    hashes = payload.get("preflight_carried_hashes")
    authenticated = payload.get("preflight_authenticated")
    del fixture
    if authenticated is not True:
        raise PreflightError(
            "relative-dose evaluation requires authenticated numerical preflight"
        )
    if not isinstance(hashes, dict) or not hashes:
        raise PreflightError(
            "relative-dose evaluation requires authenticated preflight carried hashes"
        )
    missing = [record_id for record_id in record_ids if record_id not in hashes]
    if missing:
        raise PreflightError(
            "preflight carried hashes omit evaluation record identifiers"
        )
    return {str(key): str(value) for key, value in hashes.items()}


def run_relative_worker(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    if payload.get("stage") not in {None, EVALUATION_STAGE}:
        raise PreflightError("relative-dose worker requires the evaluation stage")
    if payload.get("t013") or payload.get("sealed_test"):
        raise PreflightError("relative-dose worker refuses T013 and sealed-test access")
    if require_paid_authorization and fixture_model is None:
        require_relative_authorized()
    if (
        payload.get("direction") is not None
        or payload.get("doses") is not None
        or payload.get("relative_doses") is not None
    ):
        raise PreflightError(
            "relative-dose worker refuses caller-supplied direction or doses"
        )
    output = Path(payload["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    settings = apply_execution_settings()
    model, load_meta = load_evaluation_model(payload, fixture_model=fixture_model)
    if fixture_model is None:
        frozen = freeze_calibrated_direction(Path(payload.get("root") or "."))
        direction = frozen["direction"]
        direction_sha = frozen["sha256"]
    else:
        dim = int(getattr(getattr(model, "cfg", None), "model_dim", 0) or model.dim)
        direction = np.zeros(dim, dtype=np.float64)
        direction[0] = 1.0
        direction_sha = None
        frozen = {"ok": True, "fixture": True, "dimension": dim}
    doses = require_relative_doses(RELATIVE_DOSES)
    record_ids, token_batches = _evaluation_inputs(
        payload, fixture_model=fixture_model
    )
    n_prompts = len(token_batches)
    prompt_start = int(payload.get("prompt_start") or 0)
    if fixture_model is None and n_prompts != N_PROMPTS_PER_INVOCATION:
        raise PreflightError(
            "relative-dose GPU invocation must use the frozen prompt chunk size"
        )
    expected_hashes = _authenticated_preflight_hashes(
        payload,
        fixture=fixture_model is not None,
        record_ids=record_ids,
    )
    try:
        campaign = run_relative_p2_campaign(
            model,
            token_batches=token_batches,
            frozen_direction=direction,
            relative_doses=doses,
            n_controls=N_ISOTROPIC_CONTROLS,
            seed=CONTROL_SEED,
            enforce_full_grid=n_prompts >= P2F1_MIN_PROMPTS
            and n_prompts == N_PROSPECTIVE_EVALUATION_PROMPTS,
            prompt_indices=[prompt_start + index for index in range(n_prompts)],
            expected_carried_hashes=expected_hashes,
            record_ids=record_ids,
        )
    except Exception as exc:
        failure = {
            "ok": False,
            "stage": EVALUATION_STAGE,
            "record_ids": record_ids,
            "prompt_start": prompt_start,
            "prompt_count": n_prompts,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "raw_measurements_preserved": False,
            "scientific_gate_validated": False,
            "t013_started": False,
            "sealed_test_accessed": False,
        }
        _write(output / "result.json", failure)
        _write(output / "worker_failure.json", failure)
        _write(
            output / "monitor.json",
            {"stage": EVALUATION_STAGE, "status": "failed"},
        )
        raise
    for index, record_id in enumerate(record_ids):
        write_chunk_checkpoint(
            output / "checkpoints",
            chunk_id=f"eval_{index:04d}",
            payload={"record_id": record_id, "prompt_index": index},
        )
    consistent = True
    if expected_hashes is not None:
        rows = campaign["carried_state_consistency"]
        kinds = {row.get("kind") for row in rows}
        consistent = (
            bool(rows)
            and all(bool(row.get("consistent")) for row in rows)
            and kinds == {"treatment", "isotropic_control"}
        )
    result = {
        "ok": True,
        "stage": EVALUATION_STAGE,
        "numerical_policy": NUMERICAL_POLICY,
        "attention_backend": ATTENTION_BACKEND,
        "direction_file_sha256": direction_sha,
        "frozen_direction": {
            key: frozen[key] for key in frozen if key != "direction"
        },
        "doses": doses,
        "relative_doses": doses,
        "n_isotropic_controls": N_ISOTROPIC_CONTROLS,
        "record_ids": record_ids,
        "prompt_start": prompt_start,
        "prompt_count": n_prompts,
        "p2f1": campaign["p2f1"],
        "p2f2": campaign["p2f2"],
        "n_engineering_packs": campaign["n_engineering_packs"],
        "n_condition_forwards": campaign["n_condition_forwards"],
        "carried_state_consistency": campaign["carried_state_consistency"],
        "carried_state_consistent": consistent,
        "preflight_authenticated": bool(
            payload.get("preflight_authenticated") is True or expected_hashes is None
        ),
        "peak_memory": measure_peak_memory(),
        "execution_settings": settings,
        "load_meta": load_meta,
        "relative_evaluation_executed": True,
        "raw_measurements_preserved": True,
        "scientific_gate_validated": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "pretrained": fixture_model is None,
        "fixture": fixture_model is not None,
        "never_pool_with_original_prospective": True,
    }
    _write(output / "raw_measurements.json", result)
    _write(output / "result.json", result)
    validation = validate_evaluation_result(
        result, n_prompts=n_prompts, fixture=fixture_model is not None
    )
    result["validation"] = validation
    result["scientific_gate_validated"] = True
    result["ok"] = bool(validation["ok"])
    _write(output / "result.json", result)
    hashes = {
        "raw_measurements.json": _sha256(output / "raw_measurements.json"),
        "result.json": _sha256(output / "result.json"),
    }
    _write(output / "evidence_hashes.json", hashes)
    _write(
        output / "monitor.json",
        {
            "stage": EVALUATION_STAGE,
            "status": "complete" if result["ok"] else "scientific_gate_failed",
        },
    )
    if not result["ok"]:
        _write(
            output / "worker_failure.json",
            {
                "ok": False,
                "failures": validation["failures"],
                "raw_measurements_preserved": True,
            },
        )
        raise PreflightError(
            "relative-dose scientific gate failed after raw measurements were written"
        )
    return result


def _preflight_inputs(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None,
) -> tuple[list[str], list[list[int]]]:
    if fixture_model is not None:
        tokens = payload.get("token_batches")
        if not tokens:
            raise PreflightError("fixture preflight requires token_batches")
        ids = [f"fixture-{i}" for i in range(len(tokens))]
        return ids, [list(map(int, batch)) for batch in tokens]
    prepared = dict(payload)
    prepared["prompt_start"] = 0
    prepared["prompt_count"] = N_PROSPECTIVE_EVALUATION_PROMPTS
    return _evaluation_inputs(prepared, fixture_model=None)


def run_preflight_worker(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
    require_paid_authorization: bool = True,
) -> dict[str, Any]:
    if payload.get("stage") not in {None, PREFLIGHT_STAGE}:
        raise PreflightError("preflight worker requires the numerical-preflight stage")
    if payload.get("t013") or payload.get("sealed_test"):
        raise PreflightError("preflight worker refuses T013 and sealed-test access")
    if payload.get("run_abcd") or payload.get("intervention_packs"):
        raise PreflightError("numerical preflight refuses B-D intervention packs")
    if require_paid_authorization and fixture_model is None:
        require_relative_authorized()
    if (
        payload.get("direction") is not None
        or payload.get("doses") is not None
        or payload.get("relative_doses") is not None
    ):
        raise PreflightError(
            "preflight worker refuses caller-supplied direction or doses"
        )
    output = Path(payload["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    settings = apply_execution_settings()
    model, load_meta = load_evaluation_model(payload, fixture_model=fixture_model)
    if not hasattr(model, "capture_condition_a"):
        raise PreflightError("preflight model cannot capture authentic condition A")
    if fixture_model is None:
        frozen = freeze_calibrated_direction(Path(payload.get("root") or "."))
        direction = frozen["direction"]
        direction_sha = frozen["sha256"]
    else:
        dim = int(getattr(getattr(model, "cfg", None), "model_dim", 0) or model.dim)
        direction = np.zeros(dim, dtype=np.float64)
        direction[0] = 1.0
        direction_sha = None
        frozen = {"ok": True, "fixture": True, "dimension": dim}
    require_relative_doses(RELATIVE_DOSES)
    record_ids, token_batches = _preflight_inputs(
        payload, fixture_model=fixture_model
    )
    if fixture_model is None and len(record_ids) != N_PROSPECTIVE_EVALUATION_PROMPTS:
        raise PreflightError("numerical preflight requires all 48 evaluation prompts")
    carried_rows = []
    carried_states = []
    try:
        for record_id, tokens in zip(record_ids, token_batches, strict=True):
            captured = model.capture_condition_a(tokens=tokens)
            if captured.get("condition") != "A":
                raise PreflightError("preflight captured a non-A condition")
            carried = captured["carried_state"]
            carried_states.append(carried)
            carried_rows.append(
                {
                    "record_id": record_id,
                    "condition": "A",
                    "state_sha256": state_sha256(carried),
                    "carried_state": carried,
                    "carried_state_norm": float(
                        np.linalg.norm(np.asarray(carried, dtype=np.float64))
                    ),
                    "source": captured.get("source"),
                }
            )
            write_chunk_checkpoint(
                output / "checkpoints",
                chunk_id=f"preflight_{len(carried_rows) - 1:04d}",
                payload={"record_id": record_id, "condition": "A"},
            )
    except Exception as exc:
        failure = {
            "ok": False,
            "stage": PREFLIGHT_STAGE,
            "record_ids": record_ids,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "raw_measurements_preserved": False,
            "intervention_packs_executed": False,
            "t013_started": False,
            "sealed_test_accessed": False,
        }
        _write(output / "result.json", failure)
        _write(output / "worker_failure.json", failure)
        raise
    carried_payload = {
        "ok": True,
        "stage": PREFLIGHT_STAGE,
        "n_prompts": len(carried_rows),
        "states": carried_rows,
    }
    _write(output / "carried_states.json", carried_payload)
    preflight = evaluate_numerical_preflight(
        carried_states=carried_states,
        direction=direction,
        record_ids=record_ids,
        require_full_grid=fixture_model is None,
    )
    archive = {
        "ok": preflight["ok"],
        "stage": PREFLIGHT_STAGE,
        "n_perturbations": preflight["n_perturbations"],
        "expected_perturbations": (
            N_PREFLIGHT_PERTURBATIONS
            if fixture_model is None
            else preflight["n_perturbations"]
        ),
        "matching_algorithm": preflight["matching_algorithm"],
        "arithmetic": preflight["arithmetic"],
        "nominal_dose_approximation": False,
        "dose_definition": preflight["dose_definition"],
        "rows": preflight["rows"],
        "failures": preflight["failures"],
    }
    _write(output / "preflight_archive.json", archive)
    result = {
        "ok": bool(preflight["ok"]),
        "stage": PREFLIGHT_STAGE,
        "numerical_policy": NUMERICAL_POLICY,
        "attention_backend": ATTENTION_BACKEND,
        "direction_file_sha256": direction_sha,
        "frozen_direction": {
            key: frozen[key] for key in frozen if key != "direction"
        },
        "doses": list(RELATIVE_DOSES),
        "relative_doses": list(RELATIVE_DOSES),
        "record_ids": record_ids,
        "n_prompts": len(record_ids),
        "n_condition_a_forwards": len(record_ids),
        "n_perturbations": preflight["n_perturbations"],
        "intervention_packs_executed": False,
        "preflight": {
            key: preflight[key]
            for key in preflight
            if key != "rows"
        },
        "carried_state_hashes": {
            row["record_id"]: row["state_sha256"] for row in carried_rows
        },
        "peak_memory": measure_peak_memory(),
        "execution_settings": settings,
        "load_meta": load_meta,
        "raw_measurements_preserved": True,
        "stop_before_intervention": not bool(preflight["ok"]),
        "dose_or_prompt_changes_forbidden": True,
        "t013_started": False,
        "sealed_test_accessed": False,
        "pretrained": fixture_model is None,
        "fixture": fixture_model is not None,
        "never_pool_with_original_prospective": True,
    }
    _write(output / "raw_measurements.json", result)
    _write(output / "result.json", result)
    hashes = {
        "carried_states.json": _sha256(output / "carried_states.json"),
        "preflight_archive.json": _sha256(output / "preflight_archive.json"),
        "raw_measurements.json": _sha256(output / "raw_measurements.json"),
        "result.json": _sha256(output / "result.json"),
    }
    _write(output / "evidence_hashes.json", hashes)
    _write(
        output / "monitor.json",
        {
            "stage": PREFLIGHT_STAGE,
            "status": "complete" if result["ok"] else "numerical_preflight_failed",
        },
    )
    if not result["ok"]:
        _write(
            output / "worker_failure.json",
            {
                "ok": False,
                "failures": preflight["failures"],
                "raw_measurements_preserved": True,
                "intervention_packs_executed": False,
            },
        )
        raise PreflightError(
            "numerical preflight failed before intervention execution"
        )
    return result
