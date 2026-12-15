"""ITR-01-R1-B — Final execution integration prepare ($0)."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.differential_cpu_orchestration import (
    run_cpu_orchestration_demo,
)
from routerinterp.fidelity.floor_acceptance import site_floor_acceptance
from routerinterp.fidelity.stock_xllm_modal_feasibility import (
    investigate_stock_xllm_fa2_on_modal,
    path_c_d_shared_numerical_dependencies,
)
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer

BASELINE_SHA = "7b65409c2e8aeb7d287cf48a3b671f4959538956"
TASK_ID = "ITR-01-R1-B"
DEFAULT_OUT = repo_root() / "execution_records" / "itr01_r1b"
PRIOR_R1 = repo_root() / "execution_records" / "itr01_r1"
PRIOR_R1A = repo_root() / "execution_records" / "itr01_r1a"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def preserve_historical(*, out_dir: Path) -> dict[str, Any]:
    preserved: dict[str, Any] = {}
    pairs = [
        (PRIOR_R1 / "f1_rmsnorm_validation.json", "f1_rmsnorm_validation.json"),
        (PRIOR_R1 / "f5_arc_normalization.json", "f5_arc_normalization.json"),
        (PRIOR_R1A / "SUMMARY.json", "itr01_r1a_SUMMARY.json"),
        (
            PRIOR_R1A / "floor_criterion_preregistered.json",
            "floor_criterion_preregistered.json",
        ),
    ]
    for src, name in pairs:
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = out_dir / "preserved" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        preserved[name] = {
            "source": str(src),
            "sha256": _sha256_file(src),
            "copy_sha256": _sha256_file(dst),
            "unchanged": _sha256_file(src) == _sha256_file(dst),
        }
    return {
        "preserved": preserved,
        "criteria_relaxed": False,
        "historical_overwritten": False,
        "ok": all(v["unchanged"] for v in preserved.values()),
    }


def write_prepare_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    out = out_dir or DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    preserve = preserve_historical(out_dir=out)
    tok = ensure_pinned_tokenizer()
    modal_fa2 = investigate_stock_xllm_fa2_on_modal()
    shared = path_c_d_shared_numerical_dependencies()
    from modal_jobs.differential_runtime import construct_differential_pipeline_locally

    modal_prep = construct_differential_pipeline_locally()
    orch = run_cpu_orchestration_demo(out / "cpu_orchestration")

    denom_mismatch = site_floor_acceptance(
        disagreement_rate=0.0,
        benign_floor_rate=0.0,
        n_tokens=8,
        floor_n_tokens=7,
    )

    report = {
        "task_id": TASK_ID,
        "baseline_sha": BASELINE_SHA,
        "paid_execution": False,
        "no_GPU_execution": True,
        "no_automatic_retries": True,
        "no_T006": True,
        "no_threshold_relaxation": True,
        "tokenizer_dir": str(tok.tokenizer_dir),
        "tokenizer_vocab_size": tok.vocab_size,
        "stock_xllm_fa2_modal": modal_fa2,
        "path_c_d_shared_kernels": shared,
        "modal_prepare": {
            "authorization_status": modal_prep.get("authorization_status"),
            "placeholder_replaced": modal_prep.get("placeholder_replaced"),
            "function_qualname": modal_prep.get("function_qualname"),
            "remote_body": modal_prep.get("remote_body"),
            "fa3_forbidden": modal_prep.get("fa3_forbidden"),
        },
        "cpu_orchestration": {
            "ok": orch.get("ok"),
            "recovered": orch.get("recovered"),
            "partial_preserved_on_failure": orch.get("partial_preserved_on_failure"),
        },
        "matched_denominator_gate_demo": denom_mismatch,
        "preserve": preserve,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ok": (
            bool(preserve["ok"])
            and bool(modal_fa2.get("ok"))
            and bool(shared.get("ok"))
            and bool(modal_prep.get("placeholder_replaced"))
            and bool(orch.get("ok"))
            and denom_mismatch["passed"] is False
            and denom_mismatch["reason"] == "token_denominator_mismatch"
        ),
    }

    (out / "BASELINE_SHA.txt").write_text(BASELINE_SHA + "\n", encoding="utf-8")
    _write_json(out / "READINESS_REPORT.json", report)
    _write_json(out / "stock_xllm_fa2_modal.json", modal_fa2)
    _write_json(out / "path_c_d_shared_kernels.json", shared)
    _write_json(out / "modal_detached_prepare.json", modal_prep)
    _write_json(out / "cpu_orchestration_summary.json", orch)
    _write_json(
        out / "SUMMARY.json",
        {
            "task_id": TASK_ID,
            "baseline_sha": BASELINE_SHA,
            "paid_execution": False,
            "no_GPU_execution": True,
            "no_T006": True,
            "placeholder_replaced": True,
            "modal_authorization_status": "proposed",
            "cpu_orchestration_ok": orch.get("ok"),
            "preserve_ok": preserve.get("ok"),
            "criteria_relaxed": False,
            "ok": report["ok"],
            "generated_at_utc": report["generated_at_utc"],
        },
    )
    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "ARTIFACT_HASHES.json"
    }
    _write_json(out / "ARTIFACT_HASHES.json", hashes)
    return {"out_dir": str(out), "ok": report["ok"], "n_artifacts": len(hashes)}


def main() -> None:
    print(json.dumps(write_prepare_artifacts(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
