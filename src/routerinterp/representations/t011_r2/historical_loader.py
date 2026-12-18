"""Load historical T010-B-R1 activations for the frozen pilot sample."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.representations.t011.io import (
    artifact_root,
    refuse_forbidden_partition,
)
from routerinterp.representations.t011_r2.activations import (
    ActivationSchemaError,
    assert_activation_tensor,
    stack_capture_iterations,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    PilotIdentityError,
    load_pilot_manifest,
)
from routerinterp.representations.t011_r2.spec import PILOT_N_RECORDS


def load_historical_pilot_activations(
    root: Path,
) -> dict[str, Any]:
    """Return ``{record_id: array(8, 1536)}`` for all pilot records from T010.

    Preserves existing scientific artifacts; does not modify them.
    """
    pilot = load_pilot_manifest(root)
    base = artifact_root(root=root) / "primary"
    activations: dict[str, np.ndarray] = {}
    meta: list[dict[str, Any]] = []
    for entry in pilot["records"]:
        record_id = str(entry["record_id"])
        path = base / f"{record_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"historical artifact missing: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        refuse_forbidden_partition(payload.get("partition"))
        if payload.get("record_id") != record_id:
            raise ActivationSchemaError("artifact record_id mismatch")
        if payload.get("direction_estimated") is not False:
            raise ActivationSchemaError(
                "historical artifacts must be unestimated extractions"
            )
        expected_hash = entry.get("text_sha256")
        if expected_hash and payload.get("text_sha256") != expected_hash:
            raise PilotIdentityError(
                f"historical text_sha256 mismatch for {record_id}"
            )
        stacked = stack_capture_iterations(payload["capture"])
        activations[record_id] = assert_activation_tensor(
            stacked, record_id=record_id
        )
        meta.append(
            {
                "record_id": record_id,
                "text_sha256": payload.get("text_sha256"),
                "original_session": entry.get("original_session"),
                "research_category": entry.get("research_category"),
                "topic": entry.get("topic"),
                "source_path": str(path.relative_to(root)),
            }
        )
    if len(activations) != PILOT_N_RECORDS:
        raise ActivationSchemaError(
            f"expected {PILOT_N_RECORDS} historical activations, "
            f"got {len(activations)}"
        )
    return {
        "activations": activations,
        "records": meta,
        "n_records": len(activations),
        "source": "t010_b_r1_primary_artifacts",
        "preserves_existing_scientific_evidence": True,
    }
