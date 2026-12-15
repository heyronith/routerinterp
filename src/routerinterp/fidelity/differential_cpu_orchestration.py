"""CPU end-to-end differential orchestration fixture (ITR-01-R1-B).

Demonstrates checkpoint recovery and failure handling on a tiny Huginn fixture.
No GPU. No paid execution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from routerinterp.fidelity.differential_job import (
    build_cpu_fixture_models,
    differential_checkpoint_manifest,
    run_differential_study_checkpointed,
)
from routerinterp.fidelity.item_checkpoint import ItemCheckpointStore
from routerinterp.runtime.fixtures import expected_logical_layers


def _toy_prompts(n: int = 4) -> list[dict[str, Any]]:
    prompts = []
    for i in range(n):
        prompts.append(
            {
                "source": "cpu_fixture",
                "index": i,
                "seq_bin": 16,
                "n_tokens": 4,
                "token_ids": [1, 2, 3, 4],
                "item_id": f"cpu-{i}",
            }
        )
    return prompts


def run_cpu_orchestration_demo(root: Path) -> dict[str, Any]:
    """Full CPU orchestration: run → simulated failure → resume → complete."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ckpt = root / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    for path in ckpt.glob("*"):
        if path.is_file():
            path.unlink()

    models = build_cpu_fixture_models()
    expected_sites = expected_logical_layers(models["B"].cfg)
    prompts = _toy_prompts(4)
    expected_ids = [f"{p['source']}:{p['index']}:{p['seq_bin']}" for p in prompts]
    manifest = differential_checkpoint_manifest(
        n_expected=len(prompts),
        dataset_sha256="cpu_fixture_sha",
        git_commit_sha="cpu_fixture",
        run_id="ITR-01-R1-B-cpu-orchestration",
    )
    store = ItemCheckpointStore(ckpt, manifest=manifest)

    def tokens(prompt: dict[str, Any]) -> torch.Tensor:
        return torch.tensor([prompt["token_ids"]], dtype=torch.long)

    failure: dict[str, Any] | None = None
    try:
        run_differential_study_checkpointed(
            models=models,
            prompts=prompts,
            store=store,
            expected_sites=expected_sites,
            token_builder=tokens,
            force_path_d_eager=True,
            fail_on_prompt_key="cpu_fixture:2:16",
        )
    except RuntimeError as exc:
        failure = {
            "error_type": type(exc).__name__,
            "error": str(exc),
            "preserved_partial_checkpoints": True,
        }

    mid_coverage = store.coverage_report(expected_ids)

    summary_resume = run_differential_study_checkpointed(
        models=models,
        prompts=prompts,
        store=store,
        expected_sites=expected_sites,
        token_builder=tokens,
        force_path_d_eager=True,
        fail_on_prompt_key=None,
    )
    final_coverage = store.coverage_report(expected_ids)

    report = {
        "task_id": "ITR-01-R1-B-cpu-orchestration",
        "expected_sites": expected_sites,
        "n_prompts": len(prompts),
        "simulated_failure": failure,
        "coverage_after_failure": mid_coverage,
        "resume_summary": {
            "completed_this_invocation": summary_resume.get(
                "completed_this_invocation"
            ),
            "ok": summary_resume.get("ok"),
        },
        "final_coverage": final_coverage,
        "recovered": bool(final_coverage.get("complete_dataset_coverage")),
        "partial_preserved_on_failure": bool(mid_coverage.get("n_completed", 0) > 0)
        and failure is not None,
        "path_c_skipped_without_flash": True,
        "no_paid_execution": True,
        "ok": bool(final_coverage.get("complete_dataset_coverage"))
        and failure is not None
        and int(mid_coverage.get("n_completed", 0)) == 2,
    }
    (root / "orchestration_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return report
