"""Live BF16 fidelity and realized-norm matching on cached condition-A states."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.spec import (
    EXPECTED_DISCOVERY_SD,
    N_SIGNED_PERTURBATIONS,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_MATCH_ATOL_FRAC,
    REALIZED_NORM_RATIO_MIN,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (
    match_controls_on_realized_norm,
    realized_bf16_perturbation,
)


def state_sha256(state: Any) -> str:
    array = np.ascontiguousarray(np.asarray(state, dtype=np.float64).reshape(-1))
    return hashlib.sha256(array.tobytes()).hexdigest()


def check_signed_perturbations_from_cached_a(
    carried_state: Any,
    directions: list[dict[str, Any]],
    *,
    dose: float = EXPECTED_DISCOVERY_SD,
) -> dict[str, Any]:
    """Check all 50 signed perturbations from one cached condition-A state."""
    state = np.asarray(carried_state, dtype=np.float64).reshape(-1)
    treatment = next((row for row in directions if row.get("is_treatment")), None)
    if treatment is None:
        raise PreflightError("exploratory direction list lacks the treatment vector")
    controls = [row for row in directions if not row.get("is_treatment")]
    records: list[dict[str, Any]] = []
    for sign in (1.0, -1.0):
        requested = (
            sign * float(dose) * np.asarray(treatment["vector"], dtype=np.float64)
        )
        measured = realized_bf16_perturbation(state, requested)
        treatment_ok = bool(
            measured["directional_cosine"] >= REALIZED_COSINE_MIN
            and measured["realized_over_requested"] >= REALIZED_NORM_RATIO_MIN
        )
        records.append(
            {
                "name": treatment["name"],
                "family": "treatment",
                "sign": sign,
                "matched": True,
                "directional_cosine": float(measured["directional_cosine"]),
                "realized_over_requested": float(measured["realized_over_requested"]),
                "realized_norm": float(measured["realized_norm"]),
                "accepted": treatment_ok,
            }
        )
        matched = match_controls_on_realized_norm(
            float(measured["realized_norm"]),
            [np.asarray(row["vector"], dtype=np.float64) for row in controls],
            original_state=state,
            atol_frac=REALIZED_NORM_MATCH_ATOL_FRAC,
        )
        for row, match in zip(controls, matched["controls"], strict=True):
            accepted = bool(
                match.get("matched")
                and match.get("directional_cosine", 0.0) >= REALIZED_COSINE_MIN
                and match.get("realized_over_requested", 0.0) >= REALIZED_NORM_RATIO_MIN
            )
            records.append(
                {
                    "name": row["name"],
                    "family": row["family"],
                    "sign": sign,
                    "scale": float(match.get("scale") or 0.0),
                    "matched": bool(match.get("matched")),
                    "rel_norm_error": float(match.get("rel_norm_error") or 1.0),
                    "directional_cosine": float(match.get("directional_cosine") or 0.0),
                    "realized_over_requested": float(
                        match.get("realized_over_requested") or 0.0
                    ),
                    "realized_norm": float(match.get("realized_norm") or 0.0),
                    "accepted": accepted,
                }
            )
    if len(records) != N_SIGNED_PERTURBATIONS:
        raise PreflightError(
            f"expected {N_SIGNED_PERTURBATIONS} signed perturbations, "
            f"found {len(records)}"
        )
    ok = all(item["accepted"] for item in records)
    return {
        "ok": ok,
        "state_sha256": state_sha256(state),
        "n_signed_perturbations": len(records),
        "dose_l2": float(dose),
        "realized_cosine_min": REALIZED_COSINE_MIN,
        "realized_norm_ratio_min": REALIZED_NORM_RATIO_MIN,
        "match_atol_frac": REALIZED_NORM_MATCH_ATOL_FRAC,
        "records": records,
        "n_accepted": sum(1 for item in records if item["accepted"]),
    }


def require_signed_perturbations(result: dict[str, Any]) -> dict[str, Any]:
    if not result.get("ok"):
        raise PreflightError(
            "cached condition-A signed-perturbation check failed before interventions"
        )
    return result
