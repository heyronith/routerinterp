"""Authenticated fixture artifacts for mocked Modal transport tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal
from routerinterp.representations.ipr03_r4.integrity import (
    load_committed_discovery_evidence,
)
from routerinterp.representations.ipr03_r4.spec import (
    MIN_CONDITION_FORWARDS,
    MIN_ENGINEERING_PACKS,
    N_ISOTROPIC_CONTROLS_P2F1,
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
)
from routerinterp.representations.ipr03_r5.campaign import bind_campaign_checkpoints
from routerinterp.representations.ipr03_r5.reextraction import (
    activation_reference,
    original_manifest,
    reextraction_targets,
)
from routerinterp.representations.ipr03_r5.routing import NATURAL_CATEGORIES


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def write_routing_trace(
    path: Path,
    *,
    record_id: str,
    text_sha256: str,
    activation_sha256: str,
    n_tokens: int,
    expert: int,
) -> None:
    sites = {}
    indices = [[int(expert) % 25, (int(expert) + 1) % 25] for _ in range(n_tokens)]
    weights = [[0.7, 0.3] for _ in range(n_tokens)]
    for iteration in range(8):
        for layer in (8, 9, 10):
            sites[f"iter{iteration}_layer{layer}"] = {
                "iteration": iteration,
                "layer": layer,
                "expert_indices": indices,
                "routing_weights": weights,
            }
    _write(
        path,
        {
            "record_id": record_id,
            "text_sha256": text_sha256,
            "activation_sha256": activation_sha256,
            "n_tokens": n_tokens,
            "routing": {"sites": sites},
        },
    )


def write_authenticated_trace_dir(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    evidence = load_committed_discovery_evidence()
    manifest, manifest_sha = original_manifest()
    written = []
    for rid, meta in (manifest.get("records") or {}).items():
        ref = evidence[rid]
        write_routing_trace(
            directory / str(meta["routing_json_volume_relpath"]),
            record_id=rid,
            text_sha256=str(meta["text_sha256"]),
            activation_sha256=str(meta["activation_sha256_reference"]),
            n_tokens=int(ref["last_token_index"]) + 1,
            expert=abs(hash(rid)) % 25,
        )
        written.append(rid)
    targets = reextraction_targets()
    records = {}
    for rid in targets["target_record_ids"]:
        ref = evidence[rid]
        write_routing_trace(
            directory / f"{rid}.routing.json",
            record_id=rid,
            text_sha256=str(ref["text_sha256"]),
            activation_sha256=activation_reference(ref),
            n_tokens=int(ref["last_token_index"]) + 1,
            expert=abs(hash(rid)) % 25,
        )
        records[rid] = {
            "record_id": rid,
            "research_category": ref["research_category"],
            "topic": ref["topic"],
            "text_sha256": ref["text_sha256"],
            "activation_sha256_reference": activation_reference(ref),
            "routing_json_volume_relpath": f"{rid}.routing.json",
            "activation_npy_volume_relpath": f"{rid}.npy",
            "routing_sha256": None,
        }
        written.append(rid)
    return {
        "original_manifest_sha256": manifest_sha,
        "n_written": len(written),
        "reextraction_records": records,
        "natural_categories": list(NATURAL_CATEGORIES),
    }


def _archive_row(*, expert: int = 0) -> dict[str, Any]:
    return {
        "conditions": ["A", "B", "C", "D"],
        "expert_mass": {"A": 0.1, "B": 0.1, "C": 0.2, "D": 0.1},
        "condition_C_realization": {"realized_norm": 1.0},
        "target_expert": expert,
        "intervention_iteration": 0,
    }


def complete_engineering_result() -> dict[str, Any]:
    doses = [float(x) for x in np.linspace(0.25, 2.0, P2F1_MIN_DOSES)]
    rows = []
    realizations = []
    for dose in doses:
        prompt_archive = [_archive_row() for _ in range(P2F1_MIN_PROMPTS)]
        control_archive = [
            _archive_row()
            for _ in range(P2F1_MIN_PROMPTS * N_ISOTROPIC_CONTROLS_P2F1)
        ]
        rows.append(
            {
                "dose": dose,
                "prompt_archive": prompt_archive,
                "control_archive": control_archive,
                "prompt_realizations": [
                    {"accepted_dose": True} for _ in range(P2F1_MIN_PROMPTS)
                ],
                "paired_prompt_comparison": {
                    "unit": "prompt",
                    "n_prompts": P2F1_MIN_PROMPTS,
                    "prompts": [
                        {"n_controls": N_ISOTROPIC_CONTROLS_P2F1}
                        for _ in range(P2F1_MIN_PROMPTS)
                    ],
                    "ci_method": "paired_prompt_student_t",
                    "ci95": [0.01, 0.05],
                },
                "control_matching_complete": True,
                "routing_reproduction_verified": True,
            }
        )
        realizations.append({"dose": dose, "accepted_dose": True})
    return {
        "ok": True,
        "complete": True,
        "n_engineering_packs": MIN_ENGINEERING_PACKS,
        "n_condition_forwards": MIN_CONDITION_FORWARDS,
        "p2f1": {
            "n_prompts": P2F1_MIN_PROMPTS,
            "n_isotropic_controls": N_ISOTROPIC_CONTROLS_P2F1,
            "doses": rows,
        },
        "p2f2": {"realizations": realizations},
    }


def seal_stage_output(
    directory: Path,
    *,
    stage: str,
    campaign_id: str,
    invocation_id: str,
    remote_output: str,
    complete: bool,
    resume: bool = False,
    extra: dict[str, Any] | None = None,
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bind_campaign_checkpoints(
        directory,
        stage=stage,
        campaign_id=campaign_id,
        invocation_id=invocation_id,
        resume=resume,
        continuation=True,
    )
    progress = directory / "chunk_progress.json"
    if complete and progress.is_file():
        progress.unlink()
    summary = directory / "summary.json"
    if not complete and summary.is_file():
        summary.unlink()
    summary = {
        "ok": True,
        "complete": complete,
        "run_id": campaign_id,
        "campaign_id": campaign_id,
        "invocation_id": invocation_id,
        "output_path": remote_output,
        **(extra or {}),
    }
    name = "summary.json" if complete else "chunk_progress.json"
    _write(directory / name, summary)
    write_artifact_seal(directory)
