"""T005-S2-J — Final evidence archival (CPU-only; no GPU / no re-scoring).

Retrieves S2-I HellaSwag and paired ARC-Easy item checkpoints from a local
copy of the Modal volume artifacts, verifies coverage hashes, independently
recomputes accuracy / delta / coverage / finite-score checks, and archives
predictions + McNemar / CI statistics for GitHub.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.fidelity.arc_scoring_ambiguity import (
    arc_easy_scoring_ambiguity_resolution,
)
from routerinterp.fidelity.behavioral_acceptance import (
    evaluate_arc_easy_behavioral,
    evaluate_hellaswag_behavioral,
)
from routerinterp.fidelity.reporting import (
    accuracy_ci_from_details,
    paired_intervention_effects,
    verify_paired_item_alignment,
)

BASELINE_SHA = "3121b69279f042861ec04c6c26f3b70e52f8e833"
TASK_ID = "T005-S2-J"
VOLUME_NAME = "routerinterp-models"
HS_VOLUME_SUBDIR = "eval_checkpoints/t005s2h/hellaswag_full"
ARC_VOLUME_SUBDIR = "eval_checkpoints/t005s2h/arc_easy_paired_full"
S2I_SUMMARY_REL = "execution_records/t005s2i/SUMMARY.json"

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = REPO_ROOT / "execution_records" / "t005s2j"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise RuntimeError(f"{path}:{line_no} expected object")
            rows.append(row)
    return rows


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _is_correct(acc: Any) -> bool:
    return float(acc) >= 100.0


def verify_results_hash(results_path: Path, coverage: dict[str, Any]) -> dict[str, Any]:
    computed = _sha256_file(results_path)
    expected = coverage.get("results_sha256")
    return {
        "path": str(results_path),
        "computed_sha256": computed,
        "coverage_results_sha256": expected,
        "match": computed == expected,
        "n_expected": coverage.get("n_expected"),
        "n_completed": coverage.get("n_completed"),
        "coverage_ok": bool(coverage.get("ok")),
        "complete_dataset_coverage": bool(coverage.get("complete_dataset_coverage")),
    }


def recompute_hellaswag(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = [int(r["index"]) for r in rows]
    # Resume key for HellaSwag is dataset index (manifest.item_id_field="index").
    # Hub activity_label / item_id strings are not guaranteed unique.
    resume_keys = [str(r.get("index")) for r in rows]
    finite_ok = True
    for r in rows:
        if not _finite_number(r.get("acc")):
            finite_ok = False
            break
        for x in r.get("nll") or []:
            if not _finite_number(x):
                finite_ok = False
                break
        if not finite_ok:
            break
    n_correct = sum(1 for r in rows if _is_correct(r.get("acc")))
    acc_pp = 100.0 * n_correct / n if n else float("nan")
    details = [{"acc": float(r["acc"]), "index": int(r["index"])} for r in rows]
    coverage = {
        "n_expected": n,
        "n_completed": n,
        "n_unique_resume_keys": len(set(resume_keys)),
        "resume_key_field": "index",
        "index_contiguous_from_0": indices == list(range(n)),
        "complete_dataset_coverage": (
            indices == list(range(n)) and len(set(resume_keys)) == n
        ),
        "finite_scores": finite_ok,
        "ok": (
            n > 0
            and finite_ok
            and indices == list(range(n))
            and len(set(resume_keys)) == n
        ),
    }
    return {
        "n": n,
        "n_correct": n_correct,
        "acc_pp": acc_pp,
        "coverage": coverage,
        "wilson_ci_95": accuracy_ci_from_details(details) if details else None,
        "behavioral": evaluate_hellaswag_behavioral(acc_pp) if n else None,
    }


def recompute_arc_easy_paired(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    indices = [int(r["index"]) for r in rows]
    ids = [str(r["item_id"]) for r in rows]
    finite_ok = True
    for r in rows:
        for key in ("baseline_acc", "frozen_acc", "delta_pp"):
            if not _finite_number(r.get(key)):
                finite_ok = False
                break
        for side in ("baseline_nll", "frozen_nll"):
            for x in r.get(side) or []:
                if not _finite_number(x):
                    finite_ok = False
                    break
            if not finite_ok:
                break
        if not finite_ok:
            break
    baseline_details = [
        {
            "acc": float(r["baseline_acc"]),
            "pred": int(r["baseline_pred"]),
            "label": int(r["label"]),
            "index": int(r["index"]),
            "item_id": str(r["item_id"]),
        }
        for r in rows
    ]
    frozen_details = [
        {
            "acc": float(r["frozen_acc"]),
            "pred": int(r["frozen_pred"]),
            "label": int(r["label"]),
            "index": int(r["index"]),
            "item_id": str(r["item_id"]),
        }
        for r in rows
    ]
    alignment = verify_paired_item_alignment(baseline_details, frozen_details)
    paired = paired_intervention_effects(baseline_details, frozen_details)
    # Drop bulky per-item deltas from archived stats (predictions stay in JSONL).
    paired_slim = {k: v for k, v in paired.items() if k != "item_deltas_pp"}
    coverage = {
        "n_expected": n,
        "n_completed": n,
        "n_unique_resume_keys": len(set(ids)),
        "resume_key_field": "item_id",
        "index_contiguous_from_0": indices == list(range(n)),
        "complete_dataset_coverage": (indices == list(range(n)) and len(set(ids)) == n),
        "finite_scores": finite_ok,
        "paired_item_alignment_ok": bool(alignment.get("ok")),
        "ok": (
            n > 0
            and finite_ok
            and indices == list(range(n))
            and len(set(ids)) == n
            and bool(alignment.get("ok"))
        ),
    }
    return {
        "n": n,
        "baseline_acc_pp": paired["baseline_acc_pp"],
        "frozen_acc_pp": paired["treatment_acc_pp"],
        "delta_pp": paired["delta_pp"],
        "coverage": coverage,
        "paired_item_alignment": alignment,
        "paired_intervention": paired_slim,
        "baseline_wilson_ci_95": accuracy_ci_from_details(baseline_details),
        "frozen_wilson_ci_95": accuracy_ci_from_details(frozen_details),
        "behavioral": evaluate_arc_easy_behavioral(float(paired["delta_pp"])),
    }


def remaining_appendix_c_scoring_normalization_ambiguity() -> dict[str, Any]:
    """Document paper-underspecified scoring-normalization relative to our lock."""
    prior = arc_easy_scoring_ambiguity_resolution()
    return {
        "task_id": "T005-S2-J-APPENDIX-C-SCORING-NORMALIZATION",
        "paper_reference": "Appendix C (arXiv 2610.23036)",
        "status": "remaining_ambiguity_documented",
        "prior_resolution_record": {
            "task_id": prior.get("task_id"),
            "ambiguity_ids": [a["id"] for a in prior.get("ambiguities") or []],
            "ok": prior.get("ok"),
        },
        "remaining": [
            {
                "id": "scoring_normalization_raw_sum_nll_vs_length_norm",
                "detail": (
                    "Appendix C reports a −9.6 pp ARC-Easy effect from freezing "
                    "route identities but does not fully specify whether "
                    "continuation scoring uses raw sum NLL (Acc) versus "
                    "length-/token-normalized NLL (acc_norm / acc_token)."
                ),
                "our_lock": (
                    "Executable protocol uses raw Acc = argmin sum NLL over "
                    "choices (same lock as S2-E / S2-I). This matches the "
                    "local Appendix C wiring, not lm-eval ARC-Challenge "
                    "acc_token."
                ),
                "why_remaining": (
                    "Without an explicit Appendix C scoring-normalization "
                    "formula, absolute accuracy levels could shift under an "
                    "alternate normalization while the signed freeze delta "
                    "might still be similar. Auditors must treat Acc as the "
                    "locked metric for this repository's B2 claim."
                ),
                "not_silently_reinterpreted": True,
            },
            {
                "id": "choice_key_and_cardinality_underspecification",
                "detail": (
                    "Hub ARC-Easy mixes letter and numeric choice keys with "
                    "variable cardinality; Appendix C does not prescribe key "
                    "ordering."
                ),
                "our_lock": (
                    "order_arc_choice_keys + score all present choices "
                    "(documented in S2-I arc_scoring_ambiguity.json)."
                ),
                "why_remaining": (
                    "Paper text alone does not uniquely determine the Hub "
                    "shard collation; the executable resolution remains a "
                    "protocol lock, not a paper quote."
                ),
                "not_silently_reinterpreted": True,
            },
        ],
        "silent_reinterpretation": False,
        "ok": True,
    }


def compare_to_s2i_summary(
    *,
    hs: dict[str, Any],
    arc: dict[str, Any],
    s2i_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    if not s2i_summary:
        return {"ok": False, "reason": "missing_s2i_summary"}
    hs_ref = float(s2i_summary["hellaswag"]["acc"])
    arc_ref = float(s2i_summary["arc_easy"]["delta_pp"])
    hs_match = abs(float(hs["acc_pp"]) - hs_ref) < 1e-9
    arc_match = abs(float(arc["delta_pp"]) - arc_ref) < 1e-9
    return {
        "ok": hs_match and arc_match,
        "hellaswag_acc_pp": {
            "recomputed": hs["acc_pp"],
            "s2i_summary": hs_ref,
            "match": hs_match,
        },
        "arc_easy_delta_pp": {
            "recomputed": arc["delta_pp"],
            "s2i_summary": arc_ref,
            "match": arc_match,
        },
        "s2i_summary_path": S2I_SUMMARY_REL,
    }


def build_archive_report(
    *,
    hs_dir: Path,
    arc_dir: Path,
    s2i_summary_path: Path | None = None,
    git_commit_sha: str = BASELINE_SHA,
) -> dict[str, Any]:
    hs_results = hs_dir / "item_results.jsonl"
    hs_coverage = json.loads((hs_dir / "coverage.json").read_text(encoding="utf-8"))
    hs_manifest = json.loads((hs_dir / "manifest.json").read_text(encoding="utf-8"))
    arc_results = arc_dir / "item_results.jsonl"
    arc_coverage = json.loads((arc_dir / "coverage.json").read_text(encoding="utf-8"))
    arc_manifest = json.loads((arc_dir / "manifest.json").read_text(encoding="utf-8"))

    hs_hash = verify_results_hash(hs_results, hs_coverage)
    arc_hash = verify_results_hash(arc_results, arc_coverage)
    hs_rows = _load_jsonl(hs_results)
    arc_rows = _load_jsonl(arc_results)
    hs_stats = recompute_hellaswag(hs_rows)
    arc_stats = recompute_arc_easy_paired(arc_rows)

    s2i_summary = None
    summary_path = s2i_summary_path or (REPO_ROOT / S2I_SUMMARY_REL)
    if summary_path.is_file():
        s2i_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    vs_s2i = compare_to_s2i_summary(hs=hs_stats, arc=arc_stats, s2i_summary=s2i_summary)
    ambiguity = remaining_appendix_c_scoring_normalization_ambiguity()

    expected_hs_n = int(hs_manifest.get("n_expected") or hs_coverage.get("n_expected"))
    expected_arc_n = int(
        arc_manifest.get("n_expected") or arc_coverage.get("n_expected")
    )
    n_ok = hs_stats["n"] == expected_hs_n and arc_stats["n"] == expected_arc_n

    ok = (
        bool(hs_hash["match"])
        and bool(arc_hash["match"])
        and bool(hs_stats["coverage"]["ok"])
        and bool(arc_stats["coverage"]["ok"])
        and bool(vs_s2i.get("ok"))
        and n_ok
        and bool(ambiguity.get("ok"))
    )
    return {
        "task_id": TASK_ID,
        "baseline_sha": BASELINE_SHA,
        "git_commit_sha": git_commit_sha,
        "no_gpu": True,
        "no_benchmark_rerun": True,
        "no_T006": True,
        "source_volume": {
            "volume": VOLUME_NAME,
            "hellaswag": HS_VOLUME_SUBDIR,
            "arc_easy_paired": ARC_VOLUME_SUBDIR,
        },
        "hash_verification": {
            "hellaswag": hs_hash,
            "arc_easy_paired": arc_hash,
            "ok": bool(hs_hash["match"]) and bool(arc_hash["match"]),
        },
        "manifests": {
            "hellaswag": hs_manifest,
            "arc_easy_paired": arc_manifest,
        },
        "coverage_from_volume": {
            "hellaswag": hs_coverage,
            "arc_easy_paired": arc_coverage,
        },
        "recomputed": {
            "hellaswag": hs_stats,
            "arc_easy_paired": arc_stats,
        },
        "match_s2i_summary": vs_s2i,
        "appendix_c_scoring_normalization_ambiguity": ambiguity,
        "ok": ok,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }


def write_archive_artifacts(
    *,
    hs_src: Path,
    arc_src: Path,
    out_dir: Path | None = None,
    git_commit_sha: str = BASELINE_SHA,
    s2i_summary_path: Path | None = None,
) -> dict[str, Any]:
    """Copy raw predictions/manifests and write recalculated statistics."""
    out = out_dir or DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    hs_dst = out / "hellaswag"
    arc_dst = out / "arc_easy_paired"
    hs_dst.mkdir(parents=True, exist_ok=True)
    arc_dst.mkdir(parents=True, exist_ok=True)

    for name in ("item_results.jsonl", "manifest.json", "coverage.json"):
        shutil.copy2(hs_src / name, hs_dst / name)
        shutil.copy2(arc_src / name, arc_dst / name)

    report = build_archive_report(
        hs_dir=hs_dst,
        arc_dir=arc_dst,
        s2i_summary_path=s2i_summary_path,
        git_commit_sha=git_commit_sha,
    )

    artifacts: dict[str, Any] = {
        "SUMMARY.json": {
            "task_id": report["task_id"],
            "baseline_sha": report["baseline_sha"],
            "ok": report["ok"],
            "no_gpu": True,
            "no_T006": True,
            "hash_verification_ok": report["hash_verification"]["ok"],
            "hellaswag": {
                "n": report["recomputed"]["hellaswag"]["n"],
                "acc_pp": report["recomputed"]["hellaswag"]["acc_pp"],
                "behavioral": report["recomputed"]["hellaswag"]["behavioral"],
                "coverage": report["recomputed"]["hellaswag"]["coverage"],
                "wilson_ci_95": report["recomputed"]["hellaswag"]["wilson_ci_95"],
                "results_sha256": report["hash_verification"]["hellaswag"][
                    "computed_sha256"
                ],
            },
            "arc_easy_paired": {
                "n": report["recomputed"]["arc_easy_paired"]["n"],
                "baseline_acc_pp": report["recomputed"]["arc_easy_paired"][
                    "baseline_acc_pp"
                ],
                "frozen_acc_pp": report["recomputed"]["arc_easy_paired"][
                    "frozen_acc_pp"
                ],
                "delta_pp": report["recomputed"]["arc_easy_paired"]["delta_pp"],
                "behavioral": report["recomputed"]["arc_easy_paired"]["behavioral"],
                "coverage": report["recomputed"]["arc_easy_paired"]["coverage"],
                "paired_intervention": report["recomputed"]["arc_easy_paired"][
                    "paired_intervention"
                ],
                "results_sha256": report["hash_verification"]["arc_easy_paired"][
                    "computed_sha256"
                ],
            },
            "match_s2i_summary": report["match_s2i_summary"],
            "source_volume": report["source_volume"],
            "generated_at_utc": report["generated_at_utc"],
        },
        "hash_verification.json": report["hash_verification"],
        "recomputed_statistics.json": report["recomputed"],
        "paired_arc_inference.json": report["recomputed"]["arc_easy_paired"][
            "paired_intervention"
        ],
        "appendix_c_scoring_normalization_ambiguity.json": report[
            "appendix_c_scoring_normalization_ambiguity"
        ],
        "source_volume.json": report["source_volume"],
        "baseline_sha.txt": BASELINE_SHA + "\n",
        "ARCHIVE_REPORT.json": report,
    }

    written: dict[str, str] = {}
    for name, payload in artifacts.items():
        path = out / name
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        written[name] = str(path)

    # Artifact hashes (include raw predictions).
    hash_map: dict[str, str] = {}
    for path in sorted(out.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(out))
        if rel == "ARTIFACT_HASHES.json":
            continue
        hash_map[rel] = _sha256_file(path)
    hashes_doc = {
        "directory": "execution_records/t005s2j",
        "n_files": len(hash_map),
        "sha256": hash_map,
    }
    (out / "ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    written["ARTIFACT_HASHES.json"] = str(out / "ARTIFACT_HASHES.json")

    return {
        "ok": report["ok"],
        "out_dir": str(out),
        "written": written,
        "report_ok": report["ok"],
        "hellaswag_acc_pp": report["recomputed"]["hellaswag"]["acc_pp"],
        "arc_delta_pp": report["recomputed"]["arc_easy_paired"]["delta_pp"],
    }
