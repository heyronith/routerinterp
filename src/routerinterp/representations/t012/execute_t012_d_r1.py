"""T012-D-R1 prep: integrated execution readiness ($0; auth off)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t012.authorization_d import (
    REQUIRE_CALIBRATION_ACCEPTANCE_FOR_ANALYSIS,
    cpu_analysis_permitted,
)
from routerinterp.representations.t012.calibration_d import run_calibration_suite
from routerinterp.representations.t012.execute_t012_d import refuse_paid_execution
from routerinterp.representations.t012.integrity_d import correction_dir
from routerinterp.representations.t012.rank_regression import (
    cluster_robust_se_focus,
    ols_focus_coefficient,
)
from routerinterp.representations.t012.readiness_d import (
    READINESS_BASELINE,
    READINESS_TASK_ID,
    justify_resource_envelope,
)
from routerinterp.representations.t012.spec_d import (
    AMENDMENT_ID,
    CALIBRATION_AUTHORIZED,
    CPU_ANALYSIS_AUTHORIZED,
    GPU_REEXTRACTION_AUTHORIZED,
    N_NULL_RESAMPLES_TARGET,
    PAID_EXECUTION_AUTHORIZED,
    PROJECTED_COMBINED_CPU_ENVELOPE_USD,
    TASK_ID,
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    return obj


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        path.write_text(
            json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        path.write_text(str(payload), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_leverage_balanced_not_inconclusive() -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(0))
    n_topics, n_per = 15, 8
    n = n_topics * n_per
    x = rng.normal(size=n)
    xn = rng.normal(size=(n, 8))
    y = 0.5 * x + 0.2 * rng.normal(size=n)
    clusters = np.asarray([f"t{i // n_per}" for i in range(n)])
    full = ols_focus_coefficient(y, x, xn)
    se = cluster_robust_se_focus(
        design=full["design"],
        residuals=full["residuals"],
        clusters=clusters,
        focus_col=1,
    )
    return {
        "ok": se["unreliable_inference"] is False,
        "max_cluster_leverage_share": se["max_cluster_leverage_share"],
        "cluster_leverage_imbalance": se["cluster_leverage_imbalance"],
        "unreliable_inference": se["unreliable_inference"],
        "leverage_measure": se["leverage_measure"],
        "n_clusters": se["n_clusters"],
        "n_params": se["n_params"],
    }


def run_t012_d_r1_prep(*, root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    out = correction_dir(root) / "r1_readiness"
    out.mkdir(parents=True, exist_ok=True)

    refuse = refuse_paid_execution()
    leverage = verify_leverage_balanced_not_inconclusive()
    _write(out / "leverage_diagnostic.json", leverage)

    cal_unit = run_calibration_suite(
        mode="unit", n_sims=4, n_resamples=32, n_family_reps=2
    )
    _write(out / "calibration_unit_suite.json", cal_unit)

    envelope = justify_resource_envelope(n_bench_iters=2)
    _write(out / "resource_envelope_justification.json", envelope)

    gates = {
        "calibration_acceptance_required_for_analysis": (
            REQUIRE_CALIBRATION_ACCEPTANCE_FOR_ANALYSIS
        ),
        "cpu_analysis_permitted_without_acceptance": cpu_analysis_permitted(root=root),
        "auth_flags": {
            "CPU_ANALYSIS_AUTHORIZED": CPU_ANALYSIS_AUTHORIZED,
            "PAID_EXECUTION_AUTHORIZED": PAID_EXECUTION_AUTHORIZED,
            "CALIBRATION_AUTHORIZED": CALIBRATION_AUTHORIZED,
            "GPU_REEXTRACTION_AUTHORIZED": GPU_REEXTRACTION_AUTHORIZED,
        },
        "n_null_resamples_target": N_NULL_RESAMPLES_TARGET,
        "combined_envelope_usd": PROJECTED_COMBINED_CPU_ENVELOPE_USD,
        "statistical_amendment_unchanged": AMENDMENT_ID,
        "hypothesis_family_unchanged": True,
    }
    _write(out / "readiness_gates.json", gates)

    sha, tree = require_verified_git_sha(allow_dirty=True)
    hashes = {
        str(p.relative_to(out)): _sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    unresolved: list[str] = []
    if not leverage["ok"]:
        unresolved.append("leverage_diagnostic_still_flags_balanced_design")
    if not envelope.get("ok"):
        unresolved.append("resource_envelope_justification_failed")
    if cal_unit.get("declares_calibration_success"):
        unresolved.append("unit_suite_must_not_declare_success")

    summary = {
        "ok": bool(
            refuse["refused"]
            and leverage["ok"]
            and envelope.get("ok")
            and not cal_unit.get("declares_calibration_success")
            and not GPU_REEXTRACTION_AUTHORIZED
        ),
        "task": READINESS_TASK_ID,
        "parent_task": TASK_ID,
        "baseline": READINESS_BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "prep_spend_usd": 0.0,
        "paid_refused": refuse["refused"],
        "leverage_ok": leverage["ok"],
        "envelope_ok": envelope.get("ok"),
        "calibration_unit_declares_success": cal_unit.get(
            "declares_calibration_success"
        ),
        "require_calibration_acceptance": (
            REQUIRE_CALIBRATION_ACCEPTANCE_FOR_ANALYSIS
        ),
        "artifact_hashes": hashes,
        "unresolved_findings": unresolved,
        "stop": {
            "no_intensive_calibration": True,
            "no_genuine_analysis": True,
            "no_gpu": True,
            "await_research_lead_audit": True,
        },
    }
    _write(out / "summary.json", summary)
    lev_s = "PASS" if leverage["ok"] else "FAIL"
    env_s = "PASS" if envelope.get("ok") else "FAIL"
    cal_decl = cal_unit.get("declares_calibration_success")
    report = f"""# {READINESS_TASK_ID} — Final Integrated Execution Readiness

- Baseline: `{READINESS_BASELINE}`
- Prep git: `{sha}` (tree={tree})
- Leverage diagnostic (balanced): {lev_s}
- Calibration unit suite declares success: {cal_decl}
- Envelope justification: {env_s}
- Calibration acceptance required for analysis: \
{REQUIRE_CALIBRATION_ACCEPTANCE_FOR_ANALYSIS}
- Paid auth flags: CPU={CPU_ANALYSIS_AUTHORIZED} PAID={PAID_EXECUTION_AUTHORIZED} \
CAL={CALIBRATION_AUTHORIZED} GPU={GPU_REEXTRACTION_AUTHORIZED}
- Prep spend: $0 (env gates still block without execute tokens)

## Stop

No intensive calibration, genuine analysis, or GPU. Awaiting research-lead audit.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    return summary
