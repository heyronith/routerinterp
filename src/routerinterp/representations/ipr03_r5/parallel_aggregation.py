"""Deterministic final aggregation of the parallel production campaign."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.nine_contrast import (
    audit_session_provenance,
    freeze_direction_exports,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (
    CAMPAIGN_ID,
    N_BOOTSTRAP,
    N_PERMUTATIONS,
    R54_UNIT_ID,
    R54_UNIT_SHA256,
    SELECTED_ITERATION,
    SUPPLEMENT_ID,
    aggregate_units,
    atomic_write_json,
    file_digest,
    scientific_dir,
    unit_dir,
)
from routerinterp.representations.ipr03_r5.parallel_units import load_inputs


def run_routing_preflight_before_outputs(
    campaign_dir: Path,
    *,
    volume_root: Path = Path("/models"),
) -> dict[str, Any]:
    """Run the routing-integrity preflight and record it outside scientific output."""
    from routerinterp.execution.budget_types import repo_root
    from routerinterp.representations.ipr03_r5.parallel_campaign import lifecycle_dir
    from routerinterp.representations.ipr03_r5.routing_preflight import (
        routing_integrity_preflight,
    )

    trace_dir = Path(volume_root) / "t012/T012-B-routing-extraction-pilot"
    record_dir = lifecycle_dir(Path(campaign_dir)) / "routing_integrity_preflight"
    return routing_integrity_preflight(
        trace_dir,
        root=Path(repo_root()),
        output_dir=record_dir,
    )


def final_aggregation(
    output_dir: Path,
    *,
    execution_git_sha: str,
    volume_root: Path = Path("/models"),
    preflight_before_outputs: bool = False,
) -> dict[str, Any]:
    from routerinterp.execution.budget_types import repo_root
    from routerinterp.representations.ipr03_r2.cpu_worker import _merge_pipeline_chunks
    from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal
    from routerinterp.representations.ipr03_r4.locks import (
        build_artifact_lock,
        write_artifact_lock,
    )
    from routerinterp.representations.ipr03_r4.natural_contrasts import (
        compute_natural_contrasts,
    )
    from routerinterp.representations.ipr03_r5.routing_preflight import (
        routing_integrity_preflight,
    )

    started = time.perf_counter()
    campaign_dir = Path(output_dir)
    output_dir = scientific_dir(campaign_dir)
    inputs = load_inputs()
    binding_sha256 = inputs["binding"]["binding_sha256"]
    aggregation = aggregate_units(
        campaign_dir, binding_sha256=binding_sha256, require_complete=True
    )
    r54_path = unit_dir(campaign_dir, R54_UNIT_ID) / "result.json"
    if file_digest(r54_path) != R54_UNIT_SHA256:
        raise PreflightError("accepted R5.4 unit changed before aggregation")

    preflight = None
    if preflight_before_outputs:
        preflight = run_routing_preflight_before_outputs(
            campaign_dir, volume_root=volume_root
        )
        if not preflight.get("ok", True):
            raise PreflightError(
                "routing-integrity preflight failed before aggregation"
            )

    units = {}
    for unit_id, payload in aggregation["units"].items():
        unit = copy.deepcopy(payload)
        if unit_id == R54_UNIT_ID:
            unit["genuine_residualized_logistic_probe"] = aggregation["genuine_probes"][
                R54_UNIT_ID
            ]
            unit["genuine_residualized_logistic_probe_source"] = {
                "supplement": f"units/{SUPPLEMENT_ID}/result.json",
                "supplement_sha256": aggregation["supplement_sha256"],
                "accepted_checkpoint_sha256": R54_UNIT_SHA256,
                "accepted_statistics_recomputed": False,
            }
        units[unit_id] = unit

    grouped: dict[str, dict[str, Any]] = {}
    for unit_id in aggregation["completed_unit_ids"]:
        contrast, iteration = unit_id.rsplit("__iter_", 1)
        grouped.setdefault(contrast, {})[iteration] = units[unit_id]
    provenance = audit_session_provenance(list(inputs["records"]))
    if not provenance.get("eligible", False):
        raise PreflightError("session provenance is ineligible for analysis")
    pipeline = _merge_pipeline_chunks(
        [
            {
                "contrasts": grouped,
                "iterations": sorted(inputs["features_by_iter"]),
                "selected_iteration": SELECTED_ITERATION,
                "session_provenance": provenance,
                "parallel_execution": True,
            }
        ]
    )
    pipeline["aggregation"] = {
        key: value
        for key, value in aggregation.items()
        if key not in {"units", "genuine_probes"}
    }
    pipeline["aggregation"]["deterministic_order"] = aggregation["completed_unit_ids"]
    pipeline["n_bootstrap"] = N_BOOTSTRAP
    pipeline["n_permutations"] = N_PERMUTATIONS
    pipeline["campaign_id"] = CAMPAIGN_ID
    pipeline["execution_git_sha"] = execution_git_sha

    features = inputs["features_by_iter"]
    frozen = freeze_direction_exports(
        pipeline,
        output_dir=output_dir / "directions",
        lexical_features=features[SELECTED_ITERATION],
        lexical_texts=list(inputs["texts"]),
        lexical_labels=None,
        records=list(inputs["records"]),
        lexical_features_by_iter=features,
        lexical_topics=list(inputs["topics"]),
        production_lexical=True,
    )
    trace_dir = Path(volume_root) / "t012/T012-B-routing-extraction-pilot"
    if preflight is None:
        preflight = routing_integrity_preflight(
            trace_dir,
            root=Path(repo_root()),
            output_dir=output_dir,
        )
    else:
        atomic_write_json(output_dir / "routing_integrity_preflight.json", preflight)
    if not preflight.get("ok", True):
        raise PreflightError("routing-integrity preflight failed before aggregation")
    natural = compute_natural_contrasts(
        list(inputs["records"]),
        list(inputs["texts"]),
        fixture_inputs=False,
        trace_dir=trace_dir,
        intervention_iteration=SELECTED_ITERATION,
    )
    artifact = build_artifact_lock(
        methodology_lock_sha256=inputs["methodology_lock_sha256"],
        direction_exports=frozen,
        lexical_ensembles=frozen.get("lexical_controls") or {},
        natural_contrast_summaries=natural,
    )
    write_artifact_lock(output_dir / "artifact_lock.json", artifact)
    atomic_write_json(output_dir / "pipeline.json", pipeline)
    probe_table = {
        unit_id: {
            "auroc": probe.get("auroc"),
            "ci95_low": probe.get("ci95_low"),
            "ci95_high": probe.get("ci95_high"),
            "method": probe.get("method"),
            "result_kind": probe.get("result_kind"),
            "n_bootstrap": probe.get("n_bootstrap"),
            "selected_c": probe.get("selected_c"),
            "oof_scores_sha256": probe.get("oof_scores_sha256"),
        }
        for unit_id, probe in sorted(aggregation["genuine_probes"].items())
    }
    atomic_write_json(
        output_dir / "genuine_residualized_logistic_probes.json",
        {
            "n_units": len(probe_table),
            "units": probe_table,
            "r54_supplement_sha256": aggregation["supplement_sha256"],
        },
    )
    if file_digest(r54_path) != R54_UNIT_SHA256:
        raise PreflightError("accepted R5.4 unit changed during aggregation")
    summary = {
        "ok": True,
        "complete": True,
        "task": "IPR-03-R5.6",
        "sealed_directory": "scientific",
        "lifecycle_directory_excluded_from_seal": "lifecycle",
        "campaign_id": CAMPAIGN_ID,
        "execution_git_sha": execution_git_sha,
        "n_units": aggregation["n_completed_units"],
        "n_genuine_residualized_logistic_probes": aggregation[
            "n_genuine_residualized_logistic_probes"
        ],
        "r54_unit_sha256": file_digest(r54_path),
        "r54_unit_unchanged": True,
        "binding_sha256": binding_sha256,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": N_PERMUTATIONS,
        "selected_iteration": SELECTED_ITERATION,
        "direction_exports": len(frozen.get("directions") or {}),
        "artifact_lock_sha256": artifact["artifact_lock_sha256"],
        "methodology_lock_sha256": inputs["methodology_lock_sha256"],
        "routing_integrity_preflight_ok": bool(preflight.get("ok", True)),
        "claim_narrowing": pipeline.get("claim_narrowing"),
        "direction_export": True,
        "artifact_lock": True,
        "aggregation_seconds": time.perf_counter() - started,
        "ipr03_cleared": False,
    }
    atomic_write_json(output_dir / "summary.json", summary)
    seal = write_artifact_seal(output_dir)
    from routerinterp.representations.ipr03_r4.benchmark import verify_artifact_seal

    verification = verify_artifact_seal(output_dir)
    return {
        **summary,
        "artifact_seal_files": seal["n_files"],
        "artifact_seal_verified": verification["seal_verified"],
    }
