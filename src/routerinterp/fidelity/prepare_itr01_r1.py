"""ITR-01-R1 — Source fidelity remediation and validation preparation ($0)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.arc_normalization_cpu import (
    recompute_arc_normalization,
    write_choice_counts_jsonl,
)
from routerinterp.fidelity.behavioral_carryover import (
    build_behavioral_carryover_prepare_report,
)
from routerinterp.fidelity.differential_study import (
    PATHS,
    build_differential_study_prepare_report,
    path_runtime_config,
)
from routerinterp.runtime.norms import GroupRMSNorm, GroupRMSNormLegacyFp32Gain
from routerinterp.runtime.references import (
    ref_rmsnorm_affine,
    ref_rmsnorm_affine_legacy_fp32_gain,
)
from routerinterp.runtime.tokenizer import CheckpointTokenizer

BASELINE_SHA = "f561e4b7d0b764ec767b8b55b11ac627c33390cb"
TASK_ID = "ITR-01-R1"
DEFAULT_OUT = repo_root() / "execution_records" / "itr01_r1"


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
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def rmsnorm_f1_validation(*, seed: int = 0, dim: int = 1536) -> dict[str, Any]:
    """BF16 fixtures: legacy fails vs kernel; corrected passes."""
    torch.manual_seed(seed)
    x = torch.randn(2, 8, dim, dtype=torch.bfloat16)
    gamma = (torch.randn(dim) * 0.08).to(dtype=torch.bfloat16)

    corrected = GroupRMSNorm(dim)
    legacy = GroupRMSNormLegacyFp32Gain(dim)
    # Replace Parameter so weight dtype stays bf16 (native-inference dtype).
    corrected.weight = torch.nn.Parameter(gamma.detach().clone())
    legacy.weight = torch.nn.Parameter(gamma.detach().clone())

    y_corr = corrected(x)
    y_leg = legacy(x)
    y_ref = ref_rmsnorm_affine(x, gamma)
    y_ref_legacy = ref_rmsnorm_affine_legacy_fp32_gain(x, gamma)

    err_corr = (y_corr.float() - y_ref.float()).abs().max().item()
    err_leg_vs_kernel = (y_leg.float() - y_ref.float()).abs().max().item()
    err_leg_vs_legacy_ref = (y_leg.float() - y_ref_legacy.float()).abs().max().item()
    gain_corr = (gamma + 1.0).float()
    gain_leg = 1.0 + gamma.float()
    gain_rel = ((gain_corr - gain_leg).abs() / gain_leg.abs().clamp_min(1e-8)).max()
    n_ulp_diff = int((y_corr != y_leg).sum().item())

    return {
        "seed": seed,
        "dim": dim,
        "weight_dtype": "bfloat16",
        "corrected_vs_kernel_max_abs": err_corr,
        "legacy_vs_kernel_max_abs": err_leg_vs_kernel,
        "legacy_vs_legacy_ref_max_abs": err_leg_vs_legacy_ref,
        "gain_relative_max": float(gain_rel.item()),
        "n_output_elements_differing_bf16_bits": n_ulp_diff,
        "fraction_outputs_differ": n_ulp_diff / y_corr.numel(),
        "corrected_bit_equal_kernel": err_corr == 0.0,
        "legacy_disagrees_with_kernel": err_leg_vs_kernel > 0.0,
        "fixture_fails_under_legacy": err_leg_vs_kernel > 0.0,
        "fixture_passes_under_correction": err_corr == 0.0,
        "ok": err_corr == 0.0 and err_leg_vs_kernel > 0.0,
        "reference_derivation": {
            "source": (
                "xllm/modules/rms_norm.py (weight = self.weight + 1.0 in param "
                "dtype) + group_rms_norm_kernel.cu (x * rstd * float(γ))"
            ),
            "xllm_commit": "755c7b3a91081fe0f83500eabd53bd2490b8b745",
            "api": "routerinterp.runtime.references.ref_rmsnorm_affine",
        },
        "legacy_path": {
            "module": "GroupRMSNormLegacyFp32Gain",
            "reference": "ref_rmsnorm_affine_legacy_fp32_gain",
            "path_id": "A",
        },
    }


def reference_independence_document() -> dict[str, Any]:
    return {
        "preferred_reference": "stock_xllm_FA2_with_xllm_extension",
        "fa3_restart_forbidden": True,
        "path_C_not_independent_comparator": True,
        "fallback_limitations": (
            "If stock xLLM+FA2 is infeasible under the $5 build cap, the "
            "fallback independent reference uses kernel-semantics RMSNorm "
            "(references.py) plus SDPA-flash called from a dedicated path-D "
            "entry — not path C's HuginnMinimal wiring. This still cannot "
            "prove bit-equality to CUDA GroupRMSNorm/mgmm."
        ),
        "common_mode_validation_rejected": (
            "S2-G same-formula bit-exactness is insufficient for pretrained "
            "fidelity (ITR-01-F2)."
        ),
    }


def build_prepare_report() -> dict[str, Any]:
    f1 = rmsnorm_f1_validation()
    f2f3 = build_differential_study_prepare_report()
    f4 = build_behavioral_carryover_prepare_report()
    f5 = recompute_arc_normalization()
    # Drop bulky choice_counts from SUMMARY embedding; written separately.
    f5_slim = {k: v for k, v in f5.items() if k != "choice_counts"}
    return {
        "task_id": TASK_ID,
        "baseline_sha": BASELINE_SHA,
        "paid_execution": False,
        "no_T006": True,
        "no_automatic_retries": True,
        "no_threshold_relaxation": True,
        "preserve_historical_t005_evidence": True,
        "f1_rmsnorm": f1,
        "f2_f3_differential_study": f2f3,
        "f4_behavioral_carryover": f4,
        "f5_arc_normalization": f5_slim,
        "reference_independence": reference_independence_document(),
        "paths": [
            {
                "path_id": p.path_id,
                "config": {
                    "rmsnorm_affine_gain_mode": path_runtime_config(
                        p
                    ).rmsnorm_affine_gain_mode,
                    "attention_backend": path_runtime_config(p).attention_backend,
                },
            }
            for p in PATHS
        ],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ok": bool(f1["ok"]) and bool(f2f3["ok"]) and bool(f4["ok"]) and bool(f5["ok"]),
    }


def write_prepare_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    out = out_dir or DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)

    # Record tokenizer provenance without committing the large tokenizer.json.
    tok_src = Path("/tmp/itr01_tokenizer/tokenizer")
    if (tok_src / "tokenizer.json").is_file():
        _write_json(
            out / "tokenizer_provenance.json",
            {
                "source_volume": "routerinterp-models:moe_huginn/500b/tokenizer",
                "tokenizer_json_sha256": _sha256_file(tok_src / "tokenizer.json"),
                "tokenizer_config_sha256": _sha256_file(
                    tok_src / "tokenizer_config.json"
                ),
                "special_tokens_map_sha256": _sha256_file(
                    tok_src / "special_tokens_map.json"
                ),
                "committed_in_git": False,
                "reason": "tokenizer.json is large; hashes pin the volume artifact",
            },
        )

    report = build_prepare_report()
    f5_full = recompute_arc_normalization(
        tokenizer=CheckpointTokenizer(tok_src)
        if (tok_src / "tokenizer.json").is_file()
        else None
    )
    write_choice_counts_jsonl(
        out / "arc_easy_choice_counts.jsonl", f5_full["choice_counts"]
    )
    f5_slim = {k: v for k, v in f5_full.items() if k != "choice_counts"}
    report["f5_arc_normalization"] = f5_slim
    report["ok"] = (
        bool(report["f1_rmsnorm"]["ok"])
        and bool(report["f2_f3_differential_study"]["ok"])
        and bool(report["f4_behavioral_carryover"]["ok"])
        and bool(f5_slim["ok"])
    )

    artifacts = {
        "baseline_sha.txt": BASELINE_SHA + "\n",
        "SUMMARY.json": {
            "task_id": TASK_ID,
            "baseline_sha": BASELINE_SHA,
            "ok": report["ok"],
            "paid_execution": False,
            "no_T006": True,
            "f1_ok": report["f1_rmsnorm"]["ok"],
            "f2_f3_ok": report["f2_f3_differential_study"]["ok"],
            "f4_ok": report["f4_behavioral_carryover"]["ok"],
            "f5_ok": f5_slim["ok"],
            "f5_metrics": f5_slim["metrics"],
            "generated_at_utc": report["generated_at_utc"],
        },
        "f1_rmsnorm_validation.json": report["f1_rmsnorm"],
        "f2_f3_differential_study.json": report["f2_f3_differential_study"],
        "f4_behavioral_carryover.json": report["f4_behavioral_carryover"],
        "f5_arc_normalization.json": f5_slim,
        "reference_independence.json": report["reference_independence"],
        "backend_lock_specification.json": report["f2_f3_differential_study"][
            "backend_lock"
        ],
        "floor_criterion_preregistered.json": report["f2_f3_differential_study"][
            "floor_criterion"
        ],
        "cost_envelope.json": report["f2_f3_differential_study"]["cost_envelope"],
        "PREPARE_REPORT.json": report,
    }
    for name, payload in artifacts.items():
        _write_json(out / name, payload)

    # Prompt / subset selections as standalone files for audit.
    _write_json(
        out / "differential_prompts.json",
        report["f2_f3_differential_study"]["prompts"],
    )
    _write_json(
        out / "behavioral_subset.json",
        report["f4_behavioral_carryover"]["subset"],
    )

    hash_map: dict[str, str] = {}
    for path in sorted(out.rglob("*")):
        if not path.is_file() or path.name == "ARTIFACT_HASHES.json":
            continue
        # Skip large tokenizer model file from hash table? Include for provenance.
        hash_map[str(path.relative_to(out))] = _sha256_file(path)
    _write_json(
        out / "ARTIFACT_HASHES.json",
        {
            "directory": "execution_records/itr01_r1",
            "n_files": len(hash_map),
            "sha256": hash_map,
        },
    )
    return {
        "ok": report["ok"],
        "out_dir": str(out),
        "f5_metrics": f5_slim["metrics"],
    }
