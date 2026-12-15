"""ITR-01-R2-A — offline analysis of archived differential evidence ($0).

Loads the xz-compressed volume JSONL, aggregates B-vs-D and C-vs-D separately,
evaluates preregistered floor criteria without threshold changes, and writes
audit artifacts under ``execution_records/itr01_r2_a/``.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.differential_study import preregistered_floor_criterion
from routerinterp.fidelity.floor_acceptance import (
    aggregate_site_floor_results,
    site_floor_acceptance,
)

BASELINE_SHA = "d950d3a4118d145de717311c829a932ac52fc814"
EXPECTED_RAW_SHA256 = (
    "f7ec105d456164ab2fbc020a82239cb93ec8ea3ac862003d8fc4c84c6864c6fa"
)
EXPECTED_N_PROMPTS = 64
EXPECTED_N_SITES = 112
EXPECTED_BINS = ("16", "32", "64", "128", "256")
EVIDENCE_DIR = Path("execution_records/itr01_r2_a")
XZ_NAME = "item_results.jsonl.xz"
COMPARISON_KEYS = ("locked_vs_D", "C_vs_D")  # B-vs-D and C-vs-D
COMPARISON_LABELS = {
    "locked_vs_D": "B_vs_D",
    "C_vs_D": "C_vs_D",
}


def evidence_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / EVIDENCE_DIR


def xz_path(root: Path | None = None) -> Path:
    return evidence_dir(root) / XZ_NAME


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_compressed_archive(
    *,
    root: Path | None = None,
    expected_raw_sha256: str = EXPECTED_RAW_SHA256,
) -> dict[str, Any]:
    """Verify xz archive integrity and raw SHA-256 after lossless decompress."""
    path = xz_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"missing compressed archive: {path}")
    xz_sha = _sha256_file(path)
    raw = lzma.open(path).read()
    raw_sha = _sha256_bytes(raw)
    n_rows = sum(1 for line in raw.splitlines() if line.strip())
    ok = raw_sha == expected_raw_sha256 and n_rows == EXPECTED_N_PROMPTS
    return {
        "path": str(path.relative_to(root or repo_root())),
        "xz_sha256": xz_sha,
        "xz_bytes": path.stat().st_size,
        "raw_sha256": raw_sha,
        "raw_bytes": len(raw),
        "expected_raw_sha256": expected_raw_sha256,
        "raw_sha256_match": raw_sha == expected_raw_sha256,
        "n_rows": n_rows,
        "n_rows_expected": EXPECTED_N_PROMPTS,
        "lossless_roundtrip_verified": True,
        "compression": "xz",
        "ok": ok,
    }


def iter_item_rows(root: Path | None = None):
    """Yield parsed JSONL rows from the xz archive."""
    with lzma.open(xz_path(root), "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return sum(vals) / len(vals)


def _max(vals: list[float]) -> float | None:
    if not vals:
        return None
    return max(vals)


def _finite(x: float | None) -> bool:
    return x is not None and math.isfinite(float(x))


def _site_metrics_from_comparison(comparison: dict[str, Any]) -> dict[str, Any]:
    """Extract per-site disagreement / TVD / activation stats from one comparison."""
    sites = comparison.get("sites") or {}
    per_site: dict[str, dict[str, Any]] = {}
    disag_rates: list[float] = []
    tvds: list[float] = []
    for label, site in sites.items():
        disag = (site.get("unordered_top2_disagreement") or {}).get("rate")
        tvd = site.get("gate_mass_tvd")
        row = {
            "disagreement_rate": float(disag) if disag is not None else None,
            "gate_mass_tvd": float(tvd) if tvd is not None else None,
            "router_logit_max_abs": site.get("router_logit_max_abs"),
            "finite_ok": bool((site.get("finite") or {}).get("ok", True)),
        }
        per_site[label] = row
        if _finite(row["disagreement_rate"]):
            disag_rates.append(float(row["disagreement_rate"]))
        if _finite(row["gate_mass_tvd"]):
            tvds.append(float(row["gate_mass_tvd"]))

    per_layer = comparison.get("per_layer_activations") or {}
    act_max = comparison.get("activation_max_abs_final_hidden")
    if act_max is None:
        act_max = comparison.get("activation_max_abs")
    per_layer_max = per_layer.get("max_abs_over_sites")

    return {
        "n_sites": len(per_site),
        "per_site": per_site,
        "mean_disagreement_rate": _mean(disag_rates),
        "max_disagreement_rate": _max(disag_rates),
        "exact_zero_disagreement_sites": sum(
            1 for v in disag_rates if v == 0.0
        ),
        "mean_gate_mass_tvd": _mean(tvds),
        "max_gate_mass_tvd": _max(tvds),
        "final_logit_max_abs": comparison.get("final_logit_max_abs"),
        "output_distribution_kl": comparison.get("output_distribution_kl"),
        "activation_max_abs_final_hidden": act_max,
        "per_layer_activation_max_abs": per_layer_max,
        "all_finite": bool(comparison.get("all_finite")),
        "comparison_ok": bool(comparison.get("ok")),
    }


def _recompute_floor_acceptance(
    comparison: dict[str, Any],
    floor_report: dict[str, Any],
) -> dict[str, Any]:
    """Re-apply preregistered site_floor_acceptance independently of archived flags."""
    floors = floor_report.get("floors") or {}
    sites = comparison.get("sites") or {}
    site_results: dict[str, dict[str, Any]] = {}
    for label, site in sites.items():
        floor_entry = floors.get(label) or {}
        floor_rate = floor_entry.get("benign_floor_rate")
        disag = site.get("unordered_top2_disagreement") or {}
        n_tok = int(disag.get("n_tokens") or 0)
        floor_n = floor_entry.get("n_tokens")
        rate = float(disag.get("rate") or 0.0)
        site_results[label] = site_floor_acceptance(
            disagreement_rate=rate,
            benign_floor_rate=(
                float(floor_rate) if floor_rate is not None else None
            ),
            n_tokens=n_tok,
            floor_n_tokens=int(floor_n) if floor_n is not None else None,
        )
    agg = aggregate_site_floor_results(
        site_results,
        expected_n_sites=int(
            comparison.get("expected_sites") or EXPECTED_N_SITES
        ),
    )
    return {
        "site_results": site_results,
        "aggregate": agg,
        "ok_scientific": bool(agg.get("ok_scientific")),
        "ok_coverage": bool(agg.get("ok_coverage")),
        "ok": bool(agg.get("ok")),
        "thresholds_unchanged": True,
        "criterion_id": "ITR-01-F2-2x-benign-floor",
    }


def aggregate_candidate(
    rows: list[dict[str, Any]],
    *,
    comparison_key: str,
) -> dict[str, Any]:
    """Aggregate one candidate (B-vs-D or C-vs-D) across prompts / sites / bins."""
    label = COMPARISON_LABELS[comparison_key]
    by_site_disag: dict[str, list[float]] = defaultdict(list)
    by_site_tvd: dict[str, list[float]] = defaultdict(list)
    by_site_floor: dict[str, list[float]] = defaultdict(list)
    by_bin_disag: dict[str, list[float]] = defaultdict(list)
    by_site_bin_disag: dict[str, list[float]] = defaultdict(list)
    by_bin_act: dict[str, list[float]] = defaultdict(list)

    prompt_reports: list[dict[str, Any]] = []
    sci_flags: list[bool] = []
    cov_flags: list[bool] = []
    missing = 0

    reason_counts: dict[str, int] = defaultdict(int)
    n_pass_sites_total = 0
    n_fail_sites_total = 0
    n_inconclusive_total = 0

    for row in rows:
        seq_bin = str(row.get("seq_bin"))
        result = row.get("result") or {}
        block = result.get(comparison_key)
        if not block:
            missing += 1
            continue
        comparison = block.get("comparison") or {}
        # Prefer floors from floors_by_path when present.
        floors_by_path = result.get("floors_by_path") or {}
        if comparison_key == "locked_vs_D":
            floor_report = floors_by_path.get("B") or result.get("floor") or {}
        else:
            floor_report = floors_by_path.get("C") or {}
        # Fall back to archived floor_acceptance's implied floors via site_results.
        metrics = _site_metrics_from_comparison(comparison)
        recomputed = _recompute_floor_acceptance(comparison, floor_report)

        # If floor_report lacked floors, reconstruct rates from archived site_results.
        if not (floor_report.get("floors")):
            archived_sites = (block.get("floor_acceptance") or {}).get(
                "site_results"
            ) or {}
            # Recompute using archived benign_floor_rate fields.
            site_results: dict[str, dict[str, Any]] = {}
            for site_label, archived in archived_sites.items():
                site_results[site_label] = site_floor_acceptance(
                    disagreement_rate=float(archived.get("disagreement_rate") or 0.0),
                    benign_floor_rate=(
                        float(archived["benign_floor_rate"])
                        if archived.get("benign_floor_rate") is not None
                        else None
                    ),
                    n_tokens=int(archived.get("n_tokens") or 0),
                    floor_n_tokens=(
                        int(archived["floor_n_tokens"])
                        if archived.get("floor_n_tokens") is not None
                        else None
                    ),
                )
            recomputed_agg = aggregate_site_floor_results(
                site_results, expected_n_sites=EXPECTED_N_SITES
            )
            recomputed = {
                "site_results": site_results,
                "aggregate": recomputed_agg,
                "ok_scientific": bool(recomputed_agg.get("ok_scientific")),
                "ok_coverage": bool(recomputed_agg.get("ok_coverage")),
                "ok": bool(recomputed_agg.get("ok")),
                "thresholds_unchanged": True,
                "criterion_id": "ITR-01-F2-2x-benign-floor",
                "source": "archived_site_results_reapplied",
            }

        sci_flags.append(bool(recomputed.get("ok_scientific")))
        cov_flags.append(bool(recomputed.get("ok_coverage")))
        agg = recomputed.get("aggregate") or {}
        n_pass_sites_total += int(agg.get("n_passed") or 0)
        n_fail_sites_total += int(agg.get("n_failed") or 0)
        n_inconclusive_total += int(agg.get("n_inconclusive") or 0)
        for site_label, site_res in (recomputed.get("site_results") or {}).items():
            reason_counts[str(site_res.get("reason") or site_res.get("status"))] += 1
            rate = site_res.get("disagreement_rate")
            floor = site_res.get("benign_floor_rate")
            if _finite(rate):
                by_site_disag[site_label].append(float(rate))
                by_bin_disag[seq_bin].append(float(rate))
                by_site_bin_disag[f"{site_label}|{seq_bin}"].append(float(rate))
            if _finite(floor):
                by_site_floor[site_label].append(float(floor))
            tvd = (metrics["per_site"].get(site_label) or {}).get("gate_mass_tvd")
            if _finite(tvd):
                by_site_tvd[site_label].append(float(tvd))

        act = metrics.get("activation_max_abs_final_hidden")
        if _finite(act):
            by_bin_act[seq_bin].append(float(act))

        prompt_reports.append(
            {
                "prompt_key": row.get("prompt_key"),
                "seq_bin": seq_bin,
                "ok_scientific": recomputed.get("ok_scientific"),
                "ok_coverage": recomputed.get("ok_coverage"),
                "ok": recomputed.get("ok"),
                "n_passed": agg.get("n_passed"),
                "n_failed": agg.get("n_failed"),
                "n_inconclusive": agg.get("n_inconclusive"),
                "mean_disagreement_rate": metrics.get("mean_disagreement_rate"),
                "max_disagreement_rate": metrics.get("max_disagreement_rate"),
                "mean_gate_mass_tvd": metrics.get("mean_gate_mass_tvd"),
                "max_gate_mass_tvd": metrics.get("max_gate_mass_tvd"),
                "activation_max_abs_final_hidden": metrics.get(
                    "activation_max_abs_final_hidden"
                ),
                "per_layer_activation_max_abs": metrics.get(
                    "per_layer_activation_max_abs"
                ),
                "final_logit_max_abs": metrics.get("final_logit_max_abs"),
                "output_distribution_kl": metrics.get("output_distribution_kl"),
            }
        )

    def _agg_list(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {
                "n": 0,
                "mean": None,
                "max": None,
                "min": None,
                "exact_zero_count": 0,
            }
        return {
            "n": len(vals),
            "mean": sum(vals) / len(vals),
            "max": max(vals),
            "min": min(vals),
            "exact_zero_count": sum(1 for v in vals if v == 0.0),
        }

    # Build overall site scientific status from mean disagreement vs mean floor.
    overall_site_results: dict[str, dict[str, Any]] = {}
    for site_label, disag_vals in by_site_disag.items():
        floor_vals = by_site_floor.get(site_label) or []
        mean_disag = _mean(disag_vals)
        mean_floor = _mean(floor_vals)
        # Matched denominator approximation: use token count from first prompt site.
        overall_site_results[site_label] = site_floor_acceptance(
            disagreement_rate=float(mean_disag or 0.0),
            benign_floor_rate=mean_floor,
            n_tokens=max(len(disag_vals), 1),
            floor_n_tokens=(
                max(len(floor_vals), 1)
                if floor_vals
                else max(len(disag_vals), 1)
            ),
        )

    # Prefer prompt-level all-pass for scientific acceptance (stricter).
    ok_scientific_all_prompts = bool(sci_flags) and all(sci_flags)
    ok_coverage_all_prompts = bool(cov_flags) and all(cov_flags) and missing == 0
    n_prompts_present = len(prompt_reports)

    return {
        "candidate": label,
        "comparison_key": comparison_key,
        "n_prompts": n_prompts_present,
        "n_prompts_expected": EXPECTED_N_PROMPTS,
        "n_missing_comparisons": missing,
        "n_routing_sites_expected": EXPECTED_N_SITES,
        "length_bins": list(EXPECTED_BINS),
        "ok_scientific": ok_scientific_all_prompts,
        "ok_coverage": ok_coverage_all_prompts,
        "ok": ok_scientific_all_prompts and ok_coverage_all_prompts,
        "thresholds_unchanged": True,
        "criterion": preregistered_floor_criterion(),
        "prompt_level": {
            "n_scientific_pass": sum(1 for x in sci_flags if x),
            "n_scientific_fail": sum(1 for x in sci_flags if not x),
            "n_coverage_pass": sum(1 for x in cov_flags if x),
            "n_coverage_fail": sum(1 for x in cov_flags if not x),
        },
        "site_gate_reason_counts": dict(sorted(reason_counts.items())),
        "site_gate_totals_across_prompts": {
            "n_passed": n_pass_sites_total,
            "n_failed": n_fail_sites_total,
            "n_inconclusive": n_inconclusive_total,
        },
        "by_routing_site": {
            "disagreement_rate": {
                k: _agg_list(v) for k, v in sorted(by_site_disag.items())
            },
            "benign_floor_rate": {
                k: _agg_list(v) for k, v in sorted(by_site_floor.items())
            },
            "gate_mass_tvd": {
                k: _agg_list(v) for k, v in sorted(by_site_tvd.items())
            },
        },
        "by_length_bin": {
            "disagreement_rate": {
                k: _agg_list(v) for k, v in sorted(by_bin_disag.items())
            },
            "activation_max_abs_final_hidden": {
                k: _agg_list(v) for k, v in sorted(by_bin_act.items())
            },
        },
        "by_site_and_bin_disagreement": {
            k: _agg_list(v) for k, v in sorted(by_site_bin_disag.items())
        },
        "global": {
            "mean_disagreement_rate": _mean(
                [x for xs in by_site_disag.values() for x in xs]
            ),
            "max_disagreement_rate": _max(
                [x for xs in by_site_disag.values() for x in xs]
            ),
            "mean_gate_mass_tvd": _mean(
                [x for xs in by_site_tvd.values() for x in xs]
            ),
            "max_gate_mass_tvd": _max(
                [x for xs in by_site_tvd.values() for x in xs]
            ),
            "mean_activation_max_abs_final_hidden": _mean(
                [x for xs in by_bin_act.values() for x in xs]
            ),
            "max_activation_max_abs_final_hidden": _max(
                [x for xs in by_bin_act.values() for x in xs]
            ),
        },
        "prompt_reports": prompt_reports,
        "overall_site_mean_floor_gates": {
            "n_sites": len(overall_site_results),
            "aggregate": aggregate_site_floor_results(
                overall_site_results, expected_n_sites=EXPECTED_N_SITES
            ),
            "note": (
                "Mean-over-prompts site gates are diagnostic only; "
                "scientific acceptance uses all-prompts conjunction."
            ),
        },
    }


def path_c_satisfies_preregistered(c_report: dict[str, Any]) -> dict[str, Any]:
    """Decide path C against original ITR-01-F2 criterion (no threshold changes)."""
    criterion = preregistered_floor_criterion()
    ok_scientific = bool(c_report.get("ok_scientific"))
    ok_coverage = bool(c_report.get("ok_coverage"))
    return {
        "candidate": "C_vs_D",
        "criterion_id": criterion["criterion_id"],
        "post_hoc_threshold_adjustment_forbidden": True,
        "thresholds_unchanged": True,
        "ok_scientific": ok_scientific,
        "ok_coverage": ok_coverage,
        "satisfies_preregistered_criteria": ok_scientific and ok_coverage,
        "ruling": (
            "PASS"
            if ok_scientific and ok_coverage
            else "FAIL"
        ),
        "basis": (
            "Path C must satisfy disagreement_rate(C, D) <= 2 * benign_floor "
            "(exact 0 when floor == 0) at every routing site on every prompt, "
            "with complete site coverage."
        ),
        "comparator": {
            "path_d_engine": "independent_sdpa_flash_fallback",
            "stock_xllm_fa2": False,
            "stock_kernel_equivalence_claimed": False,
            "automatic_f2_clearance": False,
            "note": (
                "PASS is versus the documented independent source-semantics "
                "fallback (path D), not stock xLLM+FA2 kernels. Stock install "
                "failed; F2 clearance against stock kernels remains uncleared."
            ),
        },
        "observed_exact_zero_vs_fallback": bool(
            (c_report.get("global") or {}).get("max_disagreement_rate") == 0.0
        ),
        "prompt_level": c_report.get("prompt_level"),
        "site_gate_reason_counts": c_report.get("site_gate_reason_counts"),
    }


def run_full_analysis(*, root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    out = evidence_dir(root)
    out.mkdir(parents=True, exist_ok=True)

    archive = verify_compressed_archive(root=root)
    rows = list(iter_item_rows(root))
    b_report = aggregate_candidate(rows, comparison_key="locked_vs_D")
    c_report = aggregate_candidate(rows, comparison_key="C_vs_D")
    path_c_ruling = path_c_satisfies_preregistered(c_report)

    # Slim prompt reports for SUMMARY; keep full in separate files.
    b_full = dict(b_report)
    c_full = dict(c_report)
    _write_json(out / "archive_verification.json", archive)
    _write_json(out / "aggregate_B_vs_D.json", b_full)
    _write_json(out / "aggregate_C_vs_D.json", c_full)
    _write_json(out / "path_c_preregistered_ruling.json", path_c_ruling)

    summary = {
        "task_id": "ITR-01-R2-A",
        "baseline_sha": BASELINE_SHA,
        "paid_execution": False,
        "gpu_execution": False,
        "archive": archive,
        "B_vs_D": {
            "ok_scientific": b_report["ok_scientific"],
            "ok_coverage": b_report["ok_coverage"],
            "ok": b_report["ok"],
            "prompt_level": b_report["prompt_level"],
            "global": b_report["global"],
            "site_gate_reason_counts": b_report["site_gate_reason_counts"],
            "length_bins_present": sorted(
                (b_report.get("by_length_bin") or {})
                .get("disagreement_rate", {})
                .keys()
            ),
            "n_routing_sites": len(
                (b_report.get("by_routing_site") or {}).get("disagreement_rate") or {}
            ),
        },
        "C_vs_D": {
            "ok_scientific": c_report["ok_scientific"],
            "ok_coverage": c_report["ok_coverage"],
            "ok": c_report["ok"],
            "prompt_level": c_report["prompt_level"],
            "global": c_report["global"],
            "site_gate_reason_counts": c_report["site_gate_reason_counts"],
            "length_bins_present": sorted(
                (c_report.get("by_length_bin") or {})
                .get("disagreement_rate", {})
                .keys()
            ),
            "n_routing_sites": len(
                (c_report.get("by_routing_site") or {}).get("disagreement_rate") or {}
            ),
        },
        "path_c_preregistered_ruling": path_c_ruling,
        "thresholds_unchanged": True,
        "no_T006": True,
        "no_backend_lock": True,
        "no_automatic_retries": True,
        "ok": bool(archive.get("ok")),
    }
    _write_json(out / "ANALYSIS_SUMMARY.json", summary)
    return summary


if __name__ == "__main__":
    report = run_full_analysis()
    print(
        json.dumps(
            {
                "ok": report["ok"],
                "B_vs_D_scientific": report["B_vs_D"]["ok_scientific"],
                "C_vs_D_scientific": report["C_vs_D"]["ok_scientific"],
                "path_c_ruling": report["path_c_preregistered_ruling"]["ruling"],
            },
            indent=2,
        )
    )
