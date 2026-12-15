"""ITR-01-R2 prepare artifacts ($0 until paid launch)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from modal_jobs.differential_runtime import (
    construct_differential_pipeline_locally,
    write_differential_modal_prepare_artifact,
)

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.behavioral_carryover import (
    build_behavioral_carryover_prepare_report,
)
from routerinterp.fidelity.differential_estimate import differential_cost_plan
from routerinterp.fidelity.differential_job import (
    PINNED_SELECTION_SHA256,
    load_pinned_differential_prompts,
)
from routerinterp.fidelity.differential_study import preregistered_floor_criterion
from routerinterp.fidelity.path_switching import peak_memory_feasibility_report
from routerinterp.fidelity.stock_fa2_install_job import (
    STOCK_FA2_CEILING_USD,
    STOCK_FA2_RUN_ID,
)
from routerinterp.fidelity.stock_xllm_modal_feasibility import (
    investigate_stock_xllm_fa2_on_modal,
    path_c_d_shared_numerical_dependencies,
)

BASELINE_SHA = "0515510f30c6a72143b3cd10cd832e3bfee7bc54"
EVIDENCE_DIR = Path("execution_records/itr01_r2")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_itr01_r2_prepare_report() -> dict[str, Any]:
    prompts, meta = load_pinned_differential_prompts()
    prep = construct_differential_pipeline_locally()
    return {
        "task_id": "ITR-01-R2",
        "baseline_sha": BASELINE_SHA,
        "paid_execution": False,
        "preflight": {
            "single_allocation": True,
            "memory_feasibility": peak_memory_feasibility_report(),
            "pinned_prompts": meta,
            "n_prompts": len(prompts),
            "selection_sha256": PINNED_SELECTION_SHA256,
            "flash_fail_closed": True,
            "checkpoints_on_models_volume": True,
            "scientific_gates_independent_of_coverage": True,
            "detached_launch_implemented": True,
            "python_hash_forbidden": True,
            "no_remote_prompt_regen": True,
        },
        "floor_criterion_preregistered": preregistered_floor_criterion(),
        "behavioral_carryover_prepare": build_behavioral_carryover_prepare_report(),
        "cost_plan": differential_cost_plan(),
        "stock_fa2": {
            "run_id": STOCK_FA2_RUN_ID,
            "ceiling_usd": STOCK_FA2_CEILING_USD,
            "modal": investigate_stock_xllm_fa2_on_modal(),
            "no_fa3": True,
            "no_automatic_f2_clearance": True,
        },
        "path_c_d_shared_kernels": path_c_d_shared_numerical_dependencies(),
        "modal_prepare": prep,
        "no_T006": True,
        "no_automatic_retries": True,
        "ok": bool(prep.get("ok"))
        and meta["selection_sha256"] == PINNED_SELECTION_SHA256,
    }


def write_itr01_r2_artifacts(*, root: Path | None = None) -> dict[str, Any]:
    out = (root or repo_root()) / EVIDENCE_DIR
    out.mkdir(parents=True, exist_ok=True)
    report = build_itr01_r2_prepare_report()
    _write_json(out / "PREPARE_REPORT.json", report)
    _write_json(out / "SUMMARY.json", {
        "task_id": "ITR-01-R2",
        "baseline_sha": BASELINE_SHA,
        "status": "preflight_ready_pending_ci_and_activation",
        "selection_sha256": PINNED_SELECTION_SHA256,
        "paid_execution": False,
        "ok": report["ok"],
    })
    (out / "BASELINE_SHA.txt").write_text(BASELINE_SHA + "\n", encoding="utf-8")
    write_differential_modal_prepare_artifact(root=root or repo_root())
    # Preserve preregistered floor thresholds.
    _write_json(
        out / "floor_criterion_preregistered.json",
        preregistered_floor_criterion(),
    )
    hashes = {
        name: _sha256_file(out / name)
        for name in sorted(p.name for p in out.iterdir() if p.is_file())
    }
    _write_json(out / "ARTIFACT_HASHES.json", hashes)
    return report


if __name__ == "__main__":
    rep = write_itr01_r2_artifacts()
    print(json.dumps({"ok": rep["ok"], "selection_sha256": PINNED_SELECTION_SHA256}))
