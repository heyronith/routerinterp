"""Audit existing T010–T011 artifacts for router-visibility readiness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.representations.t012.spec import (
    FROZEN_DIRECTIONS_RELPATH,
    PAIRED_ACTIVATIONS_RELPATH,
    PILOT_SAMPLE_RELPATH,
    ROUTING_WINDOW_LAYERS,
)

ROUTING_FIELD_NAMES = (
    "router_logits",
    "expert_indices",
    "routing_weights",
    "scores",
    "indices",
    "tokens_per_expert",
    "routing",
    "moe",
)


def _has_routing_keys(payload: dict[str, Any], *, depth: int = 0) -> bool:
    if depth > 3:
        return False
    for key, value in payload.items():
        lk = str(key).lower()
        if any(name in lk for name in ROUTING_FIELD_NAMES):
            return True
        if isinstance(value, dict) and _has_routing_keys(value, depth=depth + 1):
            return True
    return False


def audit_activation_file(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {"path": str(path), "ok": False, "error": "not_an_object"}
    return {
        "path": str(path),
        "ok": True,
        "top_keys": sorted(payload.keys()),
        "has_routing_fields": _has_routing_keys(payload),
        "has_end_of_core_activation_markers": any(
            k in payload
            for k in (
                "activation_sha256",
                "shape",
                "n_iterations",
                "capture",
                "tokenizer",
            )
        ),
    }


def audit_existing_routing_artifacts(repo_root: Path) -> dict[str, Any]:
    """Determine whether additional routing extraction is necessary."""
    root = Path(repo_root)
    pilot_path = root / PILOT_SAMPLE_RELPATH
    directions_path = root / FROZEN_DIRECTIONS_RELPATH
    activations_root = root / PAIRED_ACTIVATIONS_RELPATH

    samples: list[dict[str, Any]] = []
    n_scanned = 0
    n_with_routing = 0
    session_dirs = (
        sorted(activations_root.glob("*")) if activations_root.is_dir() else []
    )
    for session_dir in session_dirs:
        if not session_dir.is_dir():
            continue
        for path in sorted(session_dir.glob("*.json"))[:3]:
            n_scanned += 1
            rep = audit_activation_file(path)
            samples.append(rep)
            if rep.get("has_routing_fields"):
                n_with_routing += 1

    # Also sample historical T010-B-R1 primary captures (activation-focused).
    t010 = (
        root
        / "execution_records"
        / "t010_b_r1"
        / "artifacts"
        / "extraction"
        / "primary"
    )
    t010_samples: list[dict[str, Any]] = []
    if t010.is_dir():
        for path in sorted(t010.glob("*.json"))[:2]:
            n_scanned += 1
            rep = audit_activation_file(path)
            t010_samples.append(rep)
            if rep.get("has_routing_fields"):
                n_with_routing += 1

    instrumentation_can_capture = {
        "hooks_InstrumentationRecord_routing": True,
        "RoutingTrace_fields": [
            "scores",
            "indices",
            "tokens_per_expert",
            "router_logits",
        ],
        "primary_routing_window_layers": list(ROUTING_WINDOW_LAYERS),
        "note": (
            "T007/T008 instrumentation already captures per-(iteration, layer) "
            "RoutingTrace during hooked forwards; T010/T011 extraction paths "
            "persisted end-of-core activations only and discarded routing."
        ),
    }

    additional_extraction_necessary = n_with_routing == 0
    return {
        "ok": True,
        "pilot_sample_present": pilot_path.is_file(),
        "frozen_directions_present": directions_path.is_file(),
        "paired_activations_root_present": activations_root.is_dir(),
        "n_files_scanned": n_scanned,
        "n_with_routing_fields": n_with_routing,
        "t011_r2_activation_samples": samples,
        "t010_b_r1_samples": t010_samples,
        "instrumentation_reuse": instrumentation_can_capture,
        "additional_routing_extraction_necessary": additional_extraction_necessary,
        "avoid_unnecessary_model_extraction": {
            "reuse_discovery_pilot_records": True,
            "reuse_frozen_t011_r1_directions": True,
            "reuse_path_c_instrumentation": True,
            "do_not_rerun_t011_r1_analysis": True,
            "do_not_rerun_full_discovery_extraction": True,
            "preferred_paid_job": (
                "Single discovery-pilot co-extraction that persists routing "
                "traces (layers 8–10, all iterations) aligned to existing "
                "record_ids/text_sha256; optional activation hash check against "
                "T011-R2 Path-C seals without recomputing scientific gates."
            ),
        },
        "conclusion": (
            "Additional routing-trace extraction is necessary because archived "
            "T010/T011 artifacts lack router_logits / expert indices / routing "
            "weights. Full re-extraction of discovery corpora or T011 analysis "
            "reruns are unnecessary: reuse the 120-record pilot, frozen "
            "directions, and Path-C hooked instrumentation."
            if additional_extraction_necessary
            else "Existing artifacts already expose routing fields."
        ),
    }
