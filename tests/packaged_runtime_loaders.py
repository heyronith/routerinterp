"""Exercise production input loaders from a packaged runtime layout."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    root = Path(sys.argv[1])
    trace_dir = Path(sys.argv[2])
    output = Path(sys.argv[3])
    if shutil.which("git") is not None:
        raise SystemExit("git is available on PATH; the Git-free check is invalid")
    if (root / ".git").exists():
        raise SystemExit("packaged runtime contains a Git checkout")

    results: dict[str, Any] = {
        "runtime_root": str(root),
        "git_on_path": False,
        "git_checkout_present": False,
        "stages": {},
    }

    from routerinterp.representations.ipr03_r4.benchmark import (
        load_authenticated_discovery,
    )
    from routerinterp.representations.ipr03_r4.integrity import (
        load_committed_discovery_evidence,
        verify_input_integrity,
    )

    evidence = load_committed_discovery_evidence()
    results["committed_discovery_records"] = len(evidence)

    from routerinterp.representations.ipr03_r2.cpu_worker import (
        _packaged_production_inputs,
    )

    cpu_inputs = _packaged_production_inputs()
    cpu_integrity = verify_input_integrity(cpu_inputs)
    results["stages"]["cpu_statistical_analysis"] = {
        "loader": "_packaged_production_inputs and verify_input_integrity",
        "ok": bool(cpu_integrity["ok"]),
        "n_records": cpu_integrity["n_records"],
    }
    results["stages"]["cpu_production_statistics_calibration"] = {
        "loader": "_packaged_production_inputs used by run_calibration",
        "ok": bool(cpu_integrity["ok"]),
        "n_records": len(cpu_inputs["records"]),
    }

    from routerinterp.representations.ipr03_r4.natural_contrasts import (
        compute_natural_contrasts,
    )

    natural = compute_natural_contrasts(
        cpu_inputs["records"],
        cpu_inputs["texts"],
        fixture_inputs=False,
        trace_dir=trace_dir,
        intervention_iteration=0,
    )
    results["stages"]["cpu_statistical_analysis"]["natural_contrasts_loaded"] = bool(
        natural
    )

    from routerinterp.representations.ipr03_r5.expert_selection import (
        select_engineering_expert,
    )
    from routerinterp.representations.ipr03_r5.routing import (
        audit_routing_trace_directory,
    )

    audit = audit_routing_trace_directory(trace_dir, intervention_iteration=0)
    selection = select_engineering_expert(trace_dir=trace_dir)
    results["stages"]["routing_trace_audit"] = {
        "loader": "audit_routing_trace_directory and select_engineering_expert",
        "ok": bool(audit["ok"]),
        "n_routing_files_present": audit["n_routing_files_present"],
        "selected_expert_id": selection["selected_expert_id"],
    }

    discovery = load_authenticated_discovery()
    from routerinterp.representations.ipr03_r5.engineering_inputs import (
        authenticate_engineering_inputs,
    )
    from routerinterp.representations.ipr03_r5.routing_preflight import (
        routing_integrity_preflight,
    )

    preflight = routing_integrity_preflight(trace_dir, root=root)
    engineering = authenticate_engineering_inputs(
        {
            "activations": discovery["features_by_iter"][0].tolist(),
            "activation_record_ids": [
                str(record["record_id"]) for record in discovery["records"]
            ],
        },
        trace_dir=trace_dir,
        intervention_iteration=0,
    )
    results["stages"]["gpu_engineering_validation"] = {
        "loader": (
            "routing_integrity_preflight, load_authenticated_discovery and "
            "authenticate_engineering_inputs"
        ),
        "ok": bool(preflight["ok"] and engineering["ok"]),
        "preflight_verified_records": preflight["verified_records"],
        "matching_frozen_hashes": preflight["retrospective_hash_comparison"][
            "matching_records"
        ],
        "selection_matches_frozen": preflight["selection_comparison"]["all_match"],
        "selected_expert_id": engineering["selected_expert_id"],
    }

    from routerinterp.representations.ipr03_r5.reextraction import (
        reextraction_targets,
    )

    targets = reextraction_targets()
    results["stages"]["routing_reextraction"] = {
        "loader": "reextraction_targets",
        "ok": targets["n_targets"] > 0,
        "n_targets": targets["n_targets"],
        "executed_reextraction": False,
    }
    results["ok"] = all(stage["ok"] for stage in results["stages"].values())
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ok": results["ok"], "stages": sorted(results["stages"])}))
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
