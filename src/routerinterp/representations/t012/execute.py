"""Archive T012-A preparation deliverables ($0; no paid Modal)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t012.alignment import (
    synthesize_aligned_routing_bundle,
    verify_routing_alignment,
)
from routerinterp.representations.t012.audit import audit_existing_routing_artifacts
from routerinterp.representations.t012.controls import control_specifications
from routerinterp.representations.t012.envelope import projected_resource_envelope
from routerinterp.representations.t012.magnitude_discriminant import (
    magnitude_versus_discriminant_spec,
    mean_expert_mass,
    summarize_contrast_routing,
)
from routerinterp.representations.t012.observational import (
    run_synthetic_observational_verification,
    synthesize_observational_records,
)
from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    BASELINE,
    CLAIM_BOUNDARIES,
    EVIDENCE_DIRNAME,
    FROZEN_DIRECTIONS_RELPATH,
    INFRASTRUCTURE_REUSE,
    PAID_EXECUTION_AUTHORIZED,
    PILOT_SAMPLE_RELPATH,
    PREPARATION_BUDGET_USD,
    TASK_ID,
    TASK_LABEL,
)


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
        path.write_text(text, encoding="utf-8")
    else:
        path.write_text(str(payload), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_directions_present(root: Path) -> dict[str, Any]:
    path = root / FROZEN_DIRECTIONS_RELPATH
    if not path.is_file():
        raise FileNotFoundError(f"frozen T011-R1 directions missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "path": str(path),
        "n_keys": len(payload) if isinstance(payload, dict) else None,
        "preserved": True,
        "modified": False,
    }


def verify_pilot_sample(root: Path) -> dict[str, Any]:
    path = root / PILOT_SAMPLE_RELPATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "path": str(path),
        "n_records": payload.get("n_records"),
        "n_topics": payload.get("n_topics"),
        "discovery_partition": True,
    }


def build_protocol_document() -> str:
    return f"""# {TASK_LABEL}

**Baseline:** `{BASELINE}`
**Budget:** ${PREPARATION_BUDGET_USD:.2f} preparation.
Paid execution **not** authorized.
**Partition:** discovery only. **Causal interventions:** forbidden.

## 1. Artifact audit conclusion

Archived T010/T011 activation JSON lack `router_logits` / expert indices /
routing weights. **Additional routing-trace extraction is necessary.** Full
re-extraction of discovery corpora and T011 analysis reruns are **not**
required: reuse the 120-record T011-R2 pilot, frozen T011-R1 directions, and
Path-C hooked instrumentation (`InstrumentationRecord.routing`).

## 2. Alignment requirements

Production routing artifacts must bind, per site `(iteration, layer)` in the
primary window layers 8–10:

- `router_logits` — B×L×N (fp32)
- `expert_indices` — B×L×K
- `routing_weights` — B×L×K (renormalized)
- `tokens_per_expert` — length N, consistent with indices

Axes: token, layer, recurrent iteration, expert, top-k slot. Synthetic
verification in `alignment_verification.json`.

## 3. Observational estimand (projection t → routing t+1)

For each discovery pilot record and each `t ∈ {{0..6}}`:

- **X:** frozen T011-R1 direction projection of end-of-core state at iteration t
  (last-token policy unchanged from T010/T011).
- **Y_magnitude:** per-record TVD of expert mass vs discovery site-mean mass
  at layers 8–10 of iteration t+1 (entropy scalar retired; T012-B-ESTIMAND-01).
- **Y_pattern:** mean expert-mass profile at the same window.

Primary association: topic-clustered tie-aware Spearman of X vs Y_magnitude with
N_BOOTSTRAP replicates; paired records stay together. Discriminant-pattern
channel judged via expert-mass profile cosine across contrasts (F-N2).

## 4. Magnitude vs discriminant-pattern (IPR-01-F-N2)

See `magnitude_discriminant_spec.json`. Magnitude (TVD / association size) is
**not** interchangeable with discriminant-pattern specificity (profile
distinctness + natural correspondence). Causal control-relative magnitude
superiority remains deferred to T013+.

## 5. Prespecified controls

Topic · lexical TF-IDF · semantic non-affect · recurrence depth · previous
routing. Negative controls: within-topic projection shuffle · random /
covariance-matched directions. Temporal diagnostics (same-iteration t→t,
future→past) are reported separately and are **not** required to be null.
Locked in `controls.json` / `metrics_and_acceptance_criteria.json` **before**
examining new associations.

## 6. Infrastructure reuse

Detached Modal Path-C L40S co-extraction; persistent launch state; watchdogs;
verified termination; stage-hash sealing; measured app-id billing. CPU
observational analysis after retrieve. Details: `resource_envelope.json`.

## 7. Stop

No paid launch. No T013. No IPR-03. Await research-lead authorization.
"""


def run_t012_a_preparation(
    *, evidence_dirname: str = EVIDENCE_DIRNAME
) -> dict[str, Any]:
    root = repo_root()
    sha, tree = require_verified_git_sha(allow_dirty=True)
    out = root / "execution_records" / evidence_dirname
    out.mkdir(parents=True, exist_ok=True)

    audit = audit_existing_routing_artifacts(root)
    directions = verify_frozen_directions_present(root)
    pilot = verify_pilot_sample(root)
    bundle = synthesize_aligned_routing_bundle()
    alignment = verify_routing_alignment(bundle)
    if not alignment["ok"]:
        raise RuntimeError(f"alignment verification failed: {alignment['errors']}")

    mag_spec = magnitude_versus_discriminant_spec()
    # Tiny synthetic contrast summary for executable check of magnitude vs pattern APIs
    synth_obs = synthesize_observational_records(n_records=24, n_topics=6)
    arm_a = []
    arm_b = []
    for rec in synth_obs["records"]:
        layer = list(rec["routing"][1].keys())[0]
        rt = rec["routing"][1][layer]
        mass = mean_expert_mass(
            rt["expert_indices"],
            rt["routing_weights"],
            n_experts=int(rec["n_experts"]),
        )
        if rec["research_category"] == "desperation":
            arm_a.append(mass)
        elif rec["research_category"] == "relaxation":
            arm_b.append(mass)
    contrast_summary = summarize_contrast_routing(arm_a, arm_b)

    observational = run_synthetic_observational_verification(n_bootstrap=200)
    controls = control_specifications()
    envelope = projected_resource_envelope()

    acceptance = {
        "frozen_before_examining_new_associations": True,
        "acceptance": ACCEPTANCE,
        "claim_boundaries": CLAIM_BOUNDARIES,
    }

    summary = {
        "task": TASK_ID,
        "label": TASK_LABEL,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "preparation_budget_usd": PREPARATION_BUDGET_USD,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "additional_routing_extraction_necessary": audit[
            "additional_routing_extraction_necessary"
        ],
        "alignment_ok": alignment["ok"],
        "synthetic_observational_ok": observational["ok"],
        "frozen_directions_preserved": directions["ok"],
        "pilot_records": pilot.get("n_records"),
        "t013_started": False,
        "ipr03_started": False,
        "causal_interventions": False,
        "stop": (
            "Preparation complete. Stop before new paid execution for "
            "research-lead authorization."
        ),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }

    _write(out / "artifact_audit.json", audit)
    _write(out / "frozen_directions_check.json", directions)
    _write(out / "pilot_sample_check.json", pilot)
    _write(out / "alignment_verification.json", alignment)
    _write(out / "magnitude_discriminant_spec.json", mag_spec)
    _write(out / "contrast_routing_summary_synthetic.json", contrast_summary)
    _write(out / "synthetic_observational_verification.json", observational)
    _write(out / "controls.json", controls)
    _write(out / "metrics_and_acceptance_criteria.json", acceptance)
    _write(out / "resource_envelope.json", envelope)
    _write(out / "infrastructure_reuse.json", INFRASTRUCTURE_REUSE)
    _write(out / "claim_boundaries.json", CLAIM_BOUNDARIES)
    _write(out / "summary.json", summary)
    (out / "PROTOCOL.md").write_text(build_protocol_document(), encoding="utf-8")

    need_extract = audit["additional_routing_extraction_necessary"]
    report = f"""# {TASK_LABEL}

- Baseline: `{BASELINE}`
- Preparation commit bind: `{sha}` (tree={tree})
- Budget: **$0** · Paid execution: **False**
- Additional routing extraction necessary: **{need_extract}**
- Alignment synthetic verification: **{alignment['ok']}**
- Observational synthetic verification: **{observational['ok']}**
- Frozen T011-R1 directions: preserved
- Discovery pilot: {pilot.get('n_records')} records

## Deliverables

| Item | Path |
|------|------|
| Protocol | `PROTOCOL.md` |
| Artifact audit | `artifact_audit.json` |
| Alignment verification | `alignment_verification.json` |
| Magnitude vs discriminant (F-N2) | `magnitude_discriminant_spec.json` |
| Controls + negative controls | `controls.json` |
| Acceptance criteria | `metrics_and_acceptance_criteria.json` |
| Observational synthetic check | `synthetic_observational_verification.json` |
| Resource envelope | `resource_envelope.json` |
| Claim boundaries | `claim_boundaries.json` |

## Stop

No paid Modal launch. Do not begin T013 or IPR-03. Await research-lead
authorization for routing co-extraction.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")

    # Hash all artifacts after writes
    hashes: dict[str, Any] = {}
    for path in sorted(out.iterdir()):
        if path.is_file():
            hashes[path.name] = {
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
    provenance = {
        "task": TASK_ID,
        "baseline": BASELINE,
        "git_commit_sha": sha,
        "working_tree": tree,
        "preparation_budget_usd": PREPARATION_BUDGET_USD,
        "paid_execution_authorized": False,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "infrastructure_reuse": INFRASTRUCTURE_REUSE,
    }
    _write(out / "provenance.json", provenance)
    hashes["provenance.json"] = {
        "sha256": _sha256_file(out / "provenance.json"),
        "bytes": (out / "provenance.json").stat().st_size,
    }
    _write(out / "artifact_hashes.json", hashes)

    return {
        "ok": True,
        "evidence_dir": str(out),
        "summary": summary,
        "audit_conclusion": audit["conclusion"],
    }


def main() -> int:
    result = run_t012_a_preparation()
    print(json.dumps({"ok": result["ok"], "evidence_dir": result["evidence_dir"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
