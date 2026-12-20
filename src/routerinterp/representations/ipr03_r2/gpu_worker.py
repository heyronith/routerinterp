"""GPU engineering worker — Path-C / instrumented forwards only (R4).

Refuses caller-supplied expert masses, reinjection norms, artificial forward
counters, and synthetic ``use_pretrained=False`` under authorization.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.authorization import (
    gpu_engineering_permitted,
)
from routerinterp.representations.ipr03_r2.cost_model import (
    estimate_gpu_engineering_cost,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    natural_value_patching_prep,
)
from routerinterp.representations.ipr03_r2.spec import TASK_ID
from routerinterp.representations.ipr03_r4.engineering_model import (
    InstrumentedTorchFixture,
    load_verified_path_c_engineering_model,
    run_p2_engineering_campaign,
)
from routerinterp.representations.ipr03_r4.spec import (
    MIN_CONDITION_FORWARDS,
    MIN_ENGINEERING_PACKS,
    N_ISOTROPIC_CONTROLS_P2F1,
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
)

_FORBIDDEN_PAYLOAD_KEYS = (
    "expert_mass_by_dose",
    "reinjection_post_norm_by_dose",
    "expert_mass",
)


def _load_engineering_model(payload: dict[str, Any]) -> Any:
    """Production: Path-C from volume. CI: instrumented fixture only via flag."""
    if payload.get("allow_test_fixture_loader"):
        # Test fixtures must still implement run_abcd_pack (scientific ops).
        factory = payload.get("model_factory")
        if callable(factory):
            model = factory(payload.get("model_path"))
            if not hasattr(model, "run_abcd_pack"):
                raise PreflightError(
                    "test fixture must implement run_abcd_pack; "
                    "bare forward counters are forbidden"
                )
            return model
        dim = int(payload.get("fixture_dim") or 32)
        return InstrumentedTorchFixture(dim=dim, seed=int(payload.get("seed") or 0))
    model_path = payload.get("model_path")
    if not model_path:
        raise PreflightError("pretrained path requires model_path")
    return load_verified_path_c_engineering_model(str(model_path))


def gpu_engineering_worker(payload: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(str(payload.get("output_dir") or "/tmp/ipr03_r4_gpu"))
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = output_dir / "failures"
    try:
        if not gpu_engineering_permitted():
            raise PreflightError(
                "IPR-03 GPU engineering worker refused: authorization flags not set"
            )
        if not bool(payload.get("use_pretrained")):
            raise PreflightError(
                "authorized GPU worker refuses synthetic mode (use_pretrained=False)"
            )
        for key in _FORBIDDEN_PAYLOAD_KEYS:
            if key in payload:
                raise PreflightError(
                    f"refusing caller-supplied measurement key {key!r}; "
                    "masses/reinjection must come from run_abcd_pack"
                )
        if "run_condition" in payload:
            raise PreflightError(
                "refusing payload run_condition injection; "
                "use EngineeringModel.run_abcd_pack"
            )

        cost = estimate_gpu_engineering_cost()
        # Fail-closed if projected wall exceeds timeout without chunking plan
        if (
            float(cost["projected_wall_seconds"])
            > float(cost["timeout_seconds"]) * 0.5
            and not payload.get("chunking_authorized")
        ):
            raise PreflightError(
                f"GPU runtime projection exceeds 50% timeout ({cost}); "
                "set chunking_authorized with bounded chunks or reduce workload"
            )

        model = _load_engineering_model(payload)
        dim = int(getattr(getattr(model, "cfg", None), "model_dim", 0) or 0)
        if dim <= 0:
            raise PreflightError("model.cfg.model_dim missing")

        acts = np.asarray(payload["activations"], dtype=np.float64)
        routed = np.asarray(payload["routed_to_expert"])
        if acts.shape[1] != dim:
            raise PreflightError(
                f"activation dim {acts.shape[1]} != model dim {dim}"
            )

        n_prompts = int(payload.get("n_prompts") or P2F1_MIN_PROMPTS)
        n_doses = int(payload.get("n_doses") or P2F1_MIN_DOSES)
        n_controls = int(payload.get("n_controls") or N_ISOTROPIC_CONTROLS_P2F1)
        doses = list(payload.get("doses") or np.linspace(0.25, 2.0, n_doses))
        token_batches = payload.get("token_batches")
        if not token_batches:
            # Deterministic token ids from prompt index (fixture-safe)
            token_batches = [
                list(range(8 + i, 8 + i + 16)) for i in range(n_prompts)
            ]
        if len(token_batches) < P2F1_MIN_PROMPTS:
            raise PreflightError("P2-F1 requires ≥8 token batches/prompts")

        result = run_p2_engineering_campaign(
            model,
            activations=acts,
            routed_to_expert=routed,
            token_batches=list(token_batches)[:n_prompts],
            doses=doses,
            n_controls=n_controls,
            seed=int(payload.get("seed") or 0),
        )
        result["cost_estimate"] = cost
        result["natural_value_patching"] = natural_value_patching_prep()
        result["min_packs_gate"] = MIN_ENGINEERING_PACKS
        result["min_forwards_gate"] = MIN_CONDITION_FORWARDS

        (output_dir / "engineering.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        summary = {
            "ok": True,
            "task": TASK_ID,
            "mode": "pretrained",
            "not_t013_science": True,
            "n_condition_forwards": result["n_condition_forwards"],
            "n_engineering_packs": result["n_engineering_packs"],
            "termination_checked": False,
            "verified_termination": False,
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return {**summary, "result": result}
    except Exception as exc:  # noqa: BLE001
        failure_dir.mkdir(parents=True, exist_ok=True)
        (failure_dir / "worker_failure.json").write_text(
            json.dumps(
                {
                    "ok": False,
                    "task": TASK_ID,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                    "traceback": traceback.format_exc(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        raise
