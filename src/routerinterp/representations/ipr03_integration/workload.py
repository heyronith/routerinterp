"""Worker-compatible remaining workloads and F8 chunk plans."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.benchmark import GPU_HOURLY_USD
from routerinterp.representations.ipr03_r4.chunking import build_chunk_plan
from routerinterp.representations.ipr03_r4.spec import (
    N_ISOTROPIC_CONTROLS_P2F1,
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
)
from routerinterp.representations.ipr03_r5.costs import measured_gpu_engineering_cost
from routerinterp.representations.ipr03_r5.planning import GPU_MODEL_LOAD_SECONDS
from routerinterp.representations.ipr03_r5.reextraction import reextraction_targets

T012_SECONDS_PER_RECORD = 113.62507104873657 / 120
PERSISTENCE_OVERHEAD_FRACTION = 0.10
CHECKPOINT_OVERHEAD_FRACTION = 0.10
PACKS_PER_DOSE_PROMPT = 1 + N_ISOTROPIC_CONTROLS_P2F1
FORWARDS_PER_DOSE_PROMPT = PACKS_PER_DOSE_PROMPT * 4
REEXTRACTION_TIMEOUT_SECONDS = 1900.0
GPU_TIMEOUT_SECONDS = 3600.0


def engineering_unit_ids(
    *,
    n_doses: int = P2F1_MIN_DOSES,
    n_prompts: int = P2F1_MIN_PROMPTS,
) -> list[str]:
    return [
        f"dose_{dose}_prompt_{prompt}"
        for dose in range(n_doses)
        for prompt in range(n_prompts)
    ]


def _chunk_units(
    unit_ids: list[str],
    *,
    per_unit_seconds: float,
    load_seconds: float,
    timeout_seconds: float,
    prefix: str,
) -> dict[str, Any]:
    limit = timeout_seconds * 0.5
    capacity = max(1, int((limit - load_seconds) // per_unit_seconds))
    chunks = []
    for start in range(0, len(unit_ids), capacity):
        ids = unit_ids[start : start + capacity]
        chunks.append(
            {
                "chunk_id": f"{prefix}_{len(chunks):04d}",
                "unit_ids": ids,
                "projected_seconds": load_seconds + per_unit_seconds * len(ids),
            }
        )
    return build_chunk_plan(
        unit_ids=unit_ids,
        projected_seconds=sum(chunk["projected_seconds"] for chunk in chunks),
        timeout_seconds=timeout_seconds,
        requested_plan=chunks,
    )


def reextraction_workload() -> dict[str, Any]:
    targets = reextraction_targets()
    record_ids = list(targets["target_record_ids"])
    if len(record_ids) != 600 or len(set(record_ids)) != 600:
        raise PreflightError(
            "re-extraction workload is not the 600 authenticated records"
        )
    per_record = T012_SECONDS_PER_RECORD * (
        1.0 + PERSISTENCE_OVERHEAD_FRACTION + CHECKPOINT_OVERHEAD_FRACTION
    )
    plan = _chunk_units(
        record_ids,
        per_unit_seconds=per_record,
        load_seconds=GPU_MODEL_LOAD_SECONDS,
        timeout_seconds=REEXTRACTION_TIMEOUT_SECONDS,
        prefix="reextract",
    )
    projected = sum(chunk["projected_seconds"] for chunk in plan["chunks"])
    return {
        "ok": True,
        "stage": "routing_reextraction",
        "unit_kind": "authenticated_record_id",
        "record_ids": record_ids,
        "n_records": len(record_ids),
        "targets_by_category": targets["targets_by_category"],
        "chunk_plan": plan,
        "timeout_seconds": REEXTRACTION_TIMEOUT_SECONDS,
        "projected_seconds": projected,
        "projected_usd": projected / 3600.0 * GPU_HOURLY_USD,
        "payload_fields": ["record_ids", "resume_authorized", "campaign_id"],
        "resource": {"gpu": "L40S", "cpu_cores": 4, "memory_gib": 48},
    }


def engineering_workload() -> dict[str, Any]:
    unit_ids = engineering_unit_ids()
    cost = measured_gpu_engineering_cost()
    rate = float(cost["seconds_per_forward"])
    per_unit = (
        FORWARDS_PER_DOSE_PROMPT * rate * (1.0 + CHECKPOINT_OVERHEAD_FRACTION)
    )
    plan = _chunk_units(
        unit_ids,
        per_unit_seconds=per_unit,
        load_seconds=GPU_MODEL_LOAD_SECONDS,
        timeout_seconds=GPU_TIMEOUT_SECONDS,
        prefix="gpu",
    )
    for chunk in plan["chunks"]:
        for unit_id in chunk["unit_ids"]:
            parts = unit_id.split("_")
            if len(parts) != 4 or parts[0] != "dose" or parts[2] != "prompt":
                raise PreflightError(
                    f"engineering unit is not worker-compatible: {unit_id}"
                )
        chunk["packs_per_unit"] = PACKS_PER_DOSE_PROMPT
        chunk["forwards_per_unit"] = FORWARDS_PER_DOSE_PROMPT
        chunk["complete_dose_prompt_workloads"] = True
    projected = sum(chunk["projected_seconds"] for chunk in plan["chunks"])
    covered = [unit for chunk in plan["chunks"] for unit in chunk["unit_ids"]]
    if sorted(covered) != sorted(unit_ids) or len(covered) != len(set(covered)):
        raise PreflightError("engineering chunks do not cover each dose/prompt once")
    return {
        "ok": True,
        "stage": "gpu_engineering_validation",
        "unit_kind": "dose_prompt",
        "unit_ids": unit_ids,
        "n_units": len(unit_ids),
        "packs_per_unit": PACKS_PER_DOSE_PROMPT,
        "forwards_per_unit": FORWARDS_PER_DOSE_PROMPT,
        "n_packs": len(unit_ids) * PACKS_PER_DOSE_PROMPT,
        "n_condition_forwards": len(unit_ids) * FORWARDS_PER_DOSE_PROMPT,
        "chunk_plan": plan,
        "timeout_seconds": GPU_TIMEOUT_SECONDS,
        "projected_seconds": projected,
        "projected_usd": projected / 3600.0 * GPU_HOURLY_USD,
        "seconds_per_forward": rate,
        "model_load_seconds_per_invocation": GPU_MODEL_LOAD_SECONDS,
        "payload_fields": [
            "assigned_chunk",
            "chunk_plan",
            "resume_authorized",
            "campaign_id",
        ],
        "resource": {"gpu": "L40S", "cpu_cores": 4, "memory_gib": 48},
        "worker_unit_parser": "dose_{index}_prompt_{index}",
    }


def payload_compatibility() -> dict[str, Any]:
    reextraction = reextraction_workload()
    engineering = engineering_workload()
    re_ids = [
        unit
        for chunk in reextraction["chunk_plan"]["chunks"]
        for unit in chunk["unit_ids"]
    ]
    eng_ids = [
        unit
        for chunk in engineering["chunk_plan"]["chunks"]
        for unit in chunk["unit_ids"]
    ]
    parse_ok = True
    for unit_id in eng_ids:
        parts = unit_id.split("_")
        try:
            if len(parts) != 4:
                raise ValueError(unit_id)
            int(parts[1])
            int(parts[3])
        except ValueError:
            parse_ok = False
    return {
        "ok": bool(
            re_ids == reextraction["record_ids"]
            and len(re_ids) == len(set(re_ids)) == 600
            and sorted(eng_ids) == sorted(engineering_unit_ids())
            and len(eng_ids) == len(set(eng_ids))
            and parse_ok
            and engineering["packs_per_unit"] == 33
            and engineering["forwards_per_unit"] == 132
            and engineering["n_packs"] == 792
            and engineering["n_condition_forwards"] == 3168
        ),
        "reextraction_record_ids_authenticated": re_ids == reextraction["record_ids"],
        "engineering_units_worker_compatible": parse_ok,
        "engineering_complete_dose_prompt_workloads": True,
        "n_reextraction_records": len(re_ids),
        "n_engineering_units": len(eng_ids),
        "packs_per_unit": engineering["packs_per_unit"],
        "forwards_per_unit": engineering["forwards_per_unit"],
        "resource": engineering["resource"],
    }


def workload_assessment() -> dict[str, Any]:
    reextraction = reextraction_workload()
    engineering = engineering_workload()
    half_ok = all(
        chunk["projected_seconds"] <= reextraction["timeout_seconds"] * 0.5
        for chunk in reextraction["chunk_plan"]["chunks"]
    ) and all(
        chunk["projected_seconds"] <= engineering["timeout_seconds"] * 0.5
        for chunk in engineering["chunk_plan"]["chunks"]
    )
    compatibility = payload_compatibility()
    return {
        "ok": bool(
            reextraction["ok"]
            and engineering["ok"]
            and half_ok
            and compatibility["ok"]
        ),
        "f8_half_timeout_gate": half_ok,
        "payload_compatibility": compatibility,
        "reextraction": reextraction,
        "engineering": engineering,
        "outstanding_benchmark_required": False,
        "benchmark_justification": (
            "Re-extraction uses the measured T012 extraction rate and the accepted "
            "GPU model-load time. Engineering uses the accepted slowest-sequence "
            "forward rate. Checkpoint and persistence overhead were not separately "
            "timed; each projection includes a 10% allowance. No additional "
            "benchmark is required if those allowances and the chunked 50% gate hold."
        ),
    }
