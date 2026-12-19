"""Archive T012-B production evidence and disable authorization flags."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t012.execute_production import production_evidence_dir
from routerinterp.representations.t012.spec import (
    BASELINE,
    CLAIM_BOUNDARIES,
    COMBINED_MAXIMUM_USD,
    TASK_ID,
    TASK_LABEL,
)


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    else:
        path.write_text(str(payload), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def disable_authorization_flags(*, spec_path: Path | None = None) -> dict[str, Any]:
    """Flip paid auth flags back to False in spec.py after execution."""
    root = repo_root()
    path = spec_path or (
        root / "src/routerinterp/representations/t012/spec.py"
    )
    text = path.read_text(encoding="utf-8")
    replacements = {
        "GPU_ROUTING_EXTRACTION_AUTHORIZED = True": (
            "GPU_ROUTING_EXTRACTION_AUTHORIZED = False"
        ),
        "CPU_ROUTING_ANALYSIS_AUTHORIZED = True": (
            "CPU_ROUTING_ANALYSIS_AUTHORIZED = False"
        ),
        "PAID_EXECUTION_AUTHORIZED = True": "PAID_EXECUTION_AUTHORIZED = False",
    }
    changed = []
    for old, new in replacements.items():
        if old in text:
            text = text.replace(old, new)
            changed.append(old.split()[0])
    path.write_text(text, encoding="utf-8")
    return {"ok": True, "disabled": changed, "path": str(path)}


def write_scientific_closeout(
    *,
    extraction_summary: dict[str, Any] | None = None,
    analysis_summary: dict[str, Any] | None = None,
    billing: dict[str, Any] | None = None,
    termination: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = repo_root()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    out = production_evidence_dir(root)
    out.mkdir(parents=True, exist_ok=True)

    technical = (analysis_summary or {}).get("technical_router_visibility") or {}
    positive = (analysis_summary or {}).get("positive_scientific_association") or {}
    summary = {
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "combined_maximum_usd": COMBINED_MAXIMUM_USD,
        "technical_router_visibility": technical,
        "positive_scientific_association": positive,
        "null_association_is_valid": True,
        "extraction": extraction_summary,
        "analysis": {
            "n_records": (analysis_summary or {}).get("n_records"),
            "median_across_layers_observed_spearman": (analysis_summary or {}).get(
                "median_across_layers_observed_spearman"
            ),
            "multiplicity": (analysis_summary or {}).get("multiplicity"),
        },
        "billing": billing,
        "termination": termination,
        "claim_boundaries": CLAIM_BOUNDARIES,
        "t013_started": False,
        "ipr03_started": False,
        "causal_claims": False,
        "stop": (
            "T012-B production complete. Stop for independent scientific audit. "
            "No T013, IPR-03, sealed-test access, or causal claims."
        ),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(out / "summary.json", summary)

    report = f"""# {TASK_LABEL}

- Baseline: `{BASELINE}`
- Execution bind: `{sha}` (tree={tree})
- Combined spend ceiling: ${COMBINED_MAXIMUM_USD:.2f}

## Technical router visibility

{json.dumps(technical, indent=2)}

## Positive scientific association

{json.dumps(positive, indent=2)}

A null association is a valid scientific result and does not negate technical
router visibility.

## Stop

No T013. No IPR-03. No sealed-test access. No causal claims.
Await independent scientific audit.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    _write(out / "claim_boundaries.json", CLAIM_BOUNDARIES)
    if billing is not None:
        _write(out / "measured_billing.json", billing)
    if termination is not None:
        _write(out / "verified_termination.json", termination)
    if analysis_summary is not None:
        _write(out / "statistical_results.json", analysis_summary)

    hashes: dict[str, Any] = {}
    for path in sorted(out.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(out))
            hashes[rel] = {
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
    provenance = {
        "task": TASK_ID,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    _write(out / "provenance.json", provenance)
    hashes["provenance.json"] = {
        "sha256": _sha256_file(out / "provenance.json"),
        "bytes": (out / "provenance.json").stat().st_size,
    }
    _write(out / "artifact_hashes.json", hashes)
    return {"ok": True, "evidence_dir": str(out), "summary": summary}
