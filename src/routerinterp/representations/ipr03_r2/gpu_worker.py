"""GPU engineering worker — Path-C / instrumented forwards only (R4).

Refuses caller-supplied expert masses, reinjection norms, artificial forward
counters, and synthetic ``use_pretrained=False`` under authorization.
"""

from __future__ import annotations

import hashlib
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.infrastructure import write_chunk_checkpoint
from routerinterp.representations.ipr03_r2.authorization import (
    gpu_engineering_permitted,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    abcd_comparison_metrics,
    natural_value_patching_prep,
)
from routerinterp.representations.ipr03_r2.spec import TASK_ID
from routerinterp.representations.ipr03_r4.chunking import build_chunk_plan
from routerinterp.representations.ipr03_r4.engineering_model import (
    load_verified_path_c_engineering_model,
    paired_prompt_comparison,
    run_p2_engineering_campaign,
)
from routerinterp.representations.ipr03_r4.spec import (
    MIN_CONDITION_FORWARDS,
    MIN_ENGINEERING_PACKS,
    N_ISOTROPIC_CONTROLS_P2F1,
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
)
from routerinterp.representations.ipr03_r5.costs import measured_gpu_engineering_cost

_FORBIDDEN_PAYLOAD_KEYS = (
    "expert_mass_by_dose",
    "reinjection_post_norm_by_dose",
    "expert_mass",
)


def _load_engineering_model(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
) -> Any:
    """Production loads verified Path-C. Fixture models require an explicit argument.

    Payload flags cannot grant fixture privileges.
    """
    if payload.get("allow_test_fixture_loader") or "model_factory" in payload:
        raise PreflightError(
            "production GPU worker refuses fixture loader privileges in the payload"
        )
    if fixture_model is not None:
        if not hasattr(fixture_model, "run_abcd_pack"):
            raise PreflightError("fixture model must implement run_abcd_pack")
        return fixture_model
    model_path = payload.get("model_path")
    if not model_path:
        raise PreflightError("pretrained path requires model_path")
    return load_verified_path_c_engineering_model(str(model_path))


def validate_complete_p2_workload(result: dict[str, Any]) -> dict[str, Any]:
    """Require the complete production P2-F1/P2-F2 grid and paired inference."""
    p2f1 = result.get("p2f1") or {}
    rows = list(p2f1.get("doses") or [])
    if int(result.get("n_engineering_packs") or 0) != MIN_ENGINEERING_PACKS:
        raise PreflightError(
            "P2-F1 engineering pack count "
            f"{result.get('n_engineering_packs')} != {MIN_ENGINEERING_PACKS}"
        )
    if int(result.get("n_condition_forwards") or 0) != MIN_CONDITION_FORWARDS:
        raise PreflightError(
            "P2-F2 condition forward count "
            f"{result.get('n_condition_forwards')} != {MIN_CONDITION_FORWARDS}"
        )
    required_doses = [float(x) for x in np.linspace(0.25, 2.0, P2F1_MIN_DOSES)]
    if required_doses[0] != 0.25:
        raise PreflightError("minimum engineering dose is not the registered 0.25")
    if [float(row["dose"]) for row in rows] != required_doses:
        raise PreflightError("P2-F1 dose grid differs from the production grid")
    if int(p2f1.get("n_prompts") or 0) != P2F1_MIN_PROMPTS:
        raise PreflightError("P2-F1 prompt count differs from the production count")
    if int(p2f1.get("n_isotropic_controls") or 0) != N_ISOTROPIC_CONTROLS_P2F1:
        raise PreflightError("P2-F1 isotropic control count differs from production")
    realizations = list((result.get("p2f2") or {}).get("realizations") or [])
    if len(realizations) != P2F1_MIN_DOSES or not all(
        bool(item.get("accepted_dose")) for item in realizations
    ):
        raise PreflightError("P2-F2 realizations are incomplete or rejected")
    for row in rows:
        treatment = list(row.get("prompt_archive") or [])
        controls = list(row.get("control_archive") or [])
        if len(treatment) != P2F1_MIN_PROMPTS:
            raise PreflightError(f"dose {row['dose']} lacks treatment prompt archives")
        if len(controls) != P2F1_MIN_PROMPTS * N_ISOTROPIC_CONTROLS_P2F1:
            raise PreflightError(f"dose {row['dose']} lacks isotropic control archives")
        for item in treatment + controls:
            if list(item.get("conditions") or []) != ["A", "B", "C", "D"]:
                raise PreflightError("A-D conditions are incomplete in an archive")
            if set(item.get("expert_mass") or {}) != {"A", "B", "C", "D"}:
                raise PreflightError("A-D expert masses are incomplete in an archive")
        if len(row.get("prompt_realizations") or []) != P2F1_MIN_PROMPTS or not all(
            bool(item.get("accepted_dose")) for item in row["prompt_realizations"]
        ):
            raise PreflightError(
                f"dose {row['dose']} has incomplete P2-F2 realizations"
            )
        paired = row.get("paired_prompt_comparison") or {}
        if paired.get("unit") != "prompt":
            raise PreflightError("paired inference must use prompts as the unit")
        if int(paired.get("n_prompts") or 0) != P2F1_MIN_PROMPTS:
            raise PreflightError("paired prompt inference has an incomplete prompt set")
        if len(paired.get("prompts") or []) != P2F1_MIN_PROMPTS:
            raise PreflightError("paired prompt comparison rows are incomplete")
        if any(
            int(item.get("n_controls") or 0) != N_ISOTROPIC_CONTROLS_P2F1
            for item in paired["prompts"]
        ):
            raise PreflightError("paired prompt inference lacks matched controls")
        if paired.get("ci_method") != "paired_prompt_student_t":
            raise PreflightError("paired prompt inference lacks the Student-t interval")
        if float(paired["ci95"][0]) <= 0:
            raise PreflightError(
                f"dose {row['dose']} paired prompt comparison "
                "lower bound is not above zero"
            )
        if row.get("control_matching_complete") is False:
            raise PreflightError(
                f"dose {row['dose']} has controls that are not matched on realized norm"
            )
        if row.get("routing_reproduction_verified") is False:
            raise PreflightError(
                f"dose {row['dose']} did not reproduce clamped or replayed routing"
            )
        for item in treatment + controls:
            condition_c = item.get("condition_C_realization")
            if not isinstance(condition_c, dict) or "realized_norm" not in condition_c:
                raise PreflightError(
                    f"dose {row['dose']} lacks archived condition C realization"
                )
    return {
        "ok": True,
        "n_engineering_packs": MIN_ENGINEERING_PACKS,
        "n_condition_forwards": MIN_CONDITION_FORWARDS,
        "n_prompts": P2F1_MIN_PROMPTS,
        "n_doses": P2F1_MIN_DOSES,
        "n_isotropic_controls": N_ISOTROPIC_CONTROLS_P2F1,
        "inference_unit": "prompt",
    }


def verify_measurement_expert(
    result: dict[str, Any], expected_expert: int
) -> dict[str, Any]:
    observed: set[int] = set()
    iterations: set[int] = set()
    count = 0
    for row in (result.get("p2f1") or {}).get("doses") or []:
        for item in list(row.get("prompt_archive") or []) + list(
            row.get("control_archive") or []
        ):
            if item.get("target_expert") is None:
                raise PreflightError("A-D measurement archive lacks target expert")
            observed.add(int(item["target_expert"]))
            iterations.add(int(item["intervention_iteration"]))
            count += 1
    if observed != {int(expected_expert)}:
        raise PreflightError(
            f"A-D measurements used experts {sorted(observed)}; "
            f"selected expert is {expected_expert}"
        )
    if iterations != {0}:
        raise PreflightError(
            f"A-D measurements used intervention iterations {sorted(iterations)}"
        )
    return {
        "ok": True,
        "selected_expert_id": int(expected_expert),
        "observed_experts": sorted(observed),
        "intervention_iterations": sorted(iterations),
        "n_archived_measurements": count,
    }


def _merge_dose_chunks(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine prompt/dose chunk results and recompute dose-level statistics."""
    if not parts:
        raise PreflightError("no GPU chunks completed")
    merged = dict(parts[0])
    grouped: dict[float, list[dict[str, Any]]] = {}
    packs = 0
    for part in parts:
        for row in part["p2f1"]["doses"]:
            grouped.setdefault(float(row["dose"]), []).append(row)
        packs += int(part["n_engineering_packs"])
    rows = []
    for dose, pieces in grouped.items():
        masses = [m for piece in pieces for m in piece["prompt_expert_mass"]]
        effects = [e for piece in pieces for e in piece["prompt_effects_B_minus_C"]]
        controls = [e for piece in pieces for e in piece["control_effects_B_minus_C"]]
        survival = [s for piece in pieces for s in piece["prompt_reinjection"]]
        realizations = [r for piece in pieces for r in piece["prompt_realizations"]]
        matches = [m for piece in pieces for m in piece["controls_matched_by_prompt"]]
        prompt_archive = [
            item for piece in pieces for item in piece.get("prompt_archive") or []
        ]
        paired = paired_prompt_comparison(
            effects,
            [match.get("control_effects_B_minus_C") or [] for match in matches],
        )
        if len(prompt_archive) == len(paired["prompts"]):
            for paired_row, archive_row in zip(
                paired["prompts"], prompt_archive, strict=True
            ):
                paired_row["token_sequence_sha256"] = archive_row.get(
                    "token_sequence_sha256"
                )
        control_archive = [
            item for piece in pieces for item in piece.get("control_archive") or []
        ]
        treat_mass = {
            key: float(np.mean([m[key] for m in masses]))
            for key in ("A", "B", "C", "D")
        }
        pe = np.asarray(effects, dtype=np.float64)
        mean_e = float(pe.mean())
        se = float(pe.std(ddof=1) / np.sqrt(len(pe))) if len(pe) > 1 else 0.0
        from routerinterp.representations.ipr03_r4.engineering_model import (
            student_t_critical,
        )

        critical = student_t_critical(len(pe)) if len(pe) > 1 else 0.0
        ci_low, ci_high = mean_e - critical * se, mean_e + critical * se
        ctrl = np.asarray(controls, dtype=np.float64)
        realized = {
            key: float(np.mean([r[key] for r in realizations]))
            for key in (
                "requested_norm",
                "realized_norm",
                "realized_over_requested",
                "directional_cosine",
            )
        }
        realized["accepted_dose"] = all(bool(r["accepted_dose"]) for r in realizations)
        realized["backend"] = realizations[0].get("backend")
        ratios = [float(s["survival_ratio"]) for s in survival]
        rows.append(
            {
                "dose": dose,
                "realized": realized,
                "prompt_realizations": realizations,
                "controls_matched": int(sum(m["n_matched"] for m in matches)),
                "controls_matched_by_prompt": matches,
                "abcd": abcd_comparison_metrics(expert_mass=treat_mass),
                "reinjection": {
                    "ok": True,
                    "boundary": "input_injection_before_and_after",
                    "survival_ratio": float(np.mean(ratios)),
                    "prompt_survival_ratio": ratios,
                },
                "prompt_effects_B_minus_C": effects,
                "control_effects_B_minus_C": controls,
                "prompt_expert_mass": masses,
                "prompt_reinjection": survival,
                "ci95": [ci_low, ci_high],
                "ci_excludes_0": bool(ci_low > 0 or ci_high < 0),
                "exceeds_isotropic_controls": bool(
                    mean_e > float(np.percentile(ctrl, 95))
                )
                if len(ctrl)
                else False,
                "prompt_archive": prompt_archive,
                "control_archive": control_archive,
                "paired_prompt_comparison": paired,
                "rejected_realizations": [
                    item
                    for piece in pieces
                    for item in piece.get("rejected_realizations") or []
                ],
                "control_matching_complete": all(
                    bool(piece.get("control_matching_complete", True))
                    for piece in pieces
                ),
                "p2f1_paired_lower_bound_above_zero": bool(
                    float(paired["ci95"][0]) > 0
                ),
                "routing_reproduction_verified": all(
                    bool((item.get("routing_reproduction") or {}).get("ok"))
                    for item in prompt_archive + control_archive
                ),
            }
        )
    forwards = sum(int(part.get("chunk_condition_forwards") or 0) for part in parts)
    if packs < MIN_ENGINEERING_PACKS:
        raise PreflightError(
            f"engineering packs {packs} < required {MIN_ENGINEERING_PACKS}"
        )
    if forwards < MIN_CONDITION_FORWARDS:
        raise PreflightError(
            f"condition forwards {forwards} < required {MIN_CONDITION_FORWARDS}"
        )
    if len(rows) < P2F1_MIN_DOSES:
        raise PreflightError(f"P2-F1 requires ≥{P2F1_MIN_DOSES} doses")
    merged["n_engineering_packs"] = packs
    merged["n_condition_forwards"] = forwards
    prompt_counts = {
        len(row.get("prompt_archive") or [])
        for row in rows
        if row.get("prompt_archive")
    }
    control_counts = {
        int(match.get("n_controls") or 0)
        for row in rows
        for match in row.get("controls_matched_by_prompt") or []
    }
    merged["p2f1"] = {
        **parts[0]["p2f1"],
        "doses": rows,
        "n_doses": len(rows),
        "n_prompts": max(prompt_counts)
        if prompt_counts
        else parts[0]["p2f1"].get("n_prompts"),
        "n_isotropic_controls": (
            max(control_counts)
            if control_counts
            else parts[0]["p2f1"].get("n_isotropic_controls")
        ),
    }
    merged["p2f2"] = {
        "gate": "P2-F2",
        "realizations": [r["realized"] for r in rows],
    }
    return merged


def verify_chunk_checkpoint(path: Path) -> None:
    """Reject a resumed GPU checkpoint whose recorded hash differs."""
    sidecar = Path(path).with_suffix(".sha256")
    if not sidecar.is_file():
        raise PreflightError(f"GPU checkpoint hash is missing: {Path(path).name}")
    expected = sidecar.read_text(encoding="utf-8").strip()
    observed = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if observed != expected:
        raise PreflightError(f"GPU checkpoint hash mismatch: {Path(path).name}")


def gpu_engineering_worker(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
) -> dict[str, Any]:
    output_dir = Path(str(payload.get("output_dir") or "/tmp/ipr03_r4_gpu"))
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_direction: np.ndarray | None = None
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

        if payload.get("allow_test_fixture_loader") or "model_factory" in payload:
            raise PreflightError(
                "production GPU worker refuses fixture loader privileges in the payload"
            )

        if fixture_model is None:
            from routerinterp.execution.budget_types import repo_root
            from routerinterp.representations.ipr03_r5.routing_preflight import (
                routing_integrity_preflight,
            )

            routing_integrity_preflight(
                Path(
                    str(
                        payload.get("routing_trace_dir")
                        or "/models/t012/T012-B-routing-extraction-pilot"
                    )
                ),
                root=repo_root(),
                output_dir=output_dir,
            )

        model = _load_engineering_model(payload, fixture_model=fixture_model)
        dim = int(getattr(getattr(model, "cfg", None), "model_dim", 0) or 0)
        if dim <= 0:
            raise PreflightError("model.cfg.model_dim missing")

        input_authentication: dict[str, Any] | None = None
        if fixture_model is None:
            from routerinterp.representations.ipr03_r4.benchmark import (
                load_authenticated_discovery,
            )
            from routerinterp.representations.ipr03_r5.engineering_inputs import (
                authenticate_engineering_inputs,
            )

            production_payload = dict(payload)
            if "activations" not in production_payload:
                discovery = load_authenticated_discovery()
                production_payload["activations"] = discovery["features_by_iter"][
                    0
                ].tolist()
                production_payload["activation_record_ids"] = [
                    str(record["record_id"]) for record in discovery["records"]
                ]
            trace_dir = Path(
                str(
                    payload.get("routing_trace_dir")
                    or "/models/t012/T012-B-routing-extraction-pilot"
                )
            )
            input_authentication = authenticate_engineering_inputs(
                production_payload,
                trace_dir=trace_dir,
                intervention_iteration=0,
            )
            acts = np.asarray(input_authentication["activations"], dtype=np.float64)
            routed = np.asarray(input_authentication["routed_to_expert"])
            token_batches = input_authentication["token_batches"]
            model.intervention_iteration = 0
            model.target_expert = int(input_authentication["selected_expert_id"])
            from routerinterp.representations.ipr03_r1.engineering_gates import (
                expert_targeted_direction,
            )
            from routerinterp.representations.ipr03_r5.canonical_directions import (
                load_frozen_expert_direction,
            )

            frozen_direction = load_frozen_expert_direction()
            authenticated_direction = np.asarray(
                input_authentication["direction"], dtype=np.float64
            )
            if hashlib.sha256(
                np.ascontiguousarray(frozen_direction).tobytes()
            ).hexdigest() != input_authentication[
                "direction_sha256"
            ] or not np.array_equal(frozen_direction, authenticated_direction):
                raise PreflightError(
                    "frozen expert-selection direction differs from authenticated input"
                )
            recomputed = expert_targeted_direction(acts, routed)
            input_authentication["recomputed_direction_matches_frozen"] = bool(
                np.array_equal(recomputed, frozen_direction)
            )
            input_authentication["direction_source"] = "frozen_expert_selection"
            (output_dir / "engineering_expert_selection.json").write_text(
                json.dumps(
                    input_authentication["expert_selection"],
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
        else:
            acts = np.asarray(payload["activations"], dtype=np.float64)
            routed = np.asarray(payload["routed_to_expert"])
            token_batches = payload.get("token_batches")
        if acts.shape[1] != dim:
            raise PreflightError(f"activation dim {acts.shape[1]} != model dim {dim}")

        n_prompts = int(payload.get("n_prompts") or P2F1_MIN_PROMPTS)
        n_doses = int(payload.get("n_doses") or P2F1_MIN_DOSES)
        n_controls = int(payload.get("n_controls") or N_ISOTROPIC_CONTROLS_P2F1)
        doses = list(payload.get("doses") or np.linspace(0.25, 2.0, n_doses))
        if fixture_model is None:
            required_doses = [float(x) for x in np.linspace(0.25, 2.0, P2F1_MIN_DOSES)]
            if n_prompts < P2F1_MIN_PROMPTS:
                raise PreflightError("caller-supplied prompt count weakens P2-F1")
            if n_doses < P2F1_MIN_DOSES or len(doses) < P2F1_MIN_DOSES:
                raise PreflightError("caller-supplied dose count weakens P2-F1")
            if n_controls < N_ISOTROPIC_CONTROLS_P2F1:
                raise PreflightError("caller-supplied control count weakens P2-F1")
            if "doses" in payload and [float(x) for x in doses] != required_doses:
                raise PreflightError(
                    "caller-supplied doses differ from the production dose grid"
                )
            if "seed" in payload and int(payload["seed"]) != 0:
                raise PreflightError(
                    "caller-supplied isotropic-control seed differs from production"
                )
            n_prompts = P2F1_MIN_PROMPTS
            n_doses = P2F1_MIN_DOSES
            n_controls = N_ISOTROPIC_CONTROLS_P2F1
            doses = required_doses
        cost = measured_gpu_engineering_cost(n_controls=n_controls)
        if fixture_model is not None and not token_batches:
            # Fixture-only token ids. Production refuses missing authenticated prompts.
            token_batches = [list(range(8 + i, 8 + i + 16)) for i in range(n_prompts)]
        if not token_batches:
            raise PreflightError(
                "production GPU engineering requires authenticated token batches"
            )
        if fixture_model is None:
            n_prompts = len(token_batches)
        if len(token_batches) < P2F1_MIN_PROMPTS:
            raise PreflightError("P2-F1 requires ≥8 token batches/prompts")

        doses = [float(x) for x in doses]
        batches = list(token_batches)[:n_prompts]
        unit_ids = [
            f"dose_{di}_prompt_{pi}"
            for di in range(len(doses))
            for pi in range(len(batches))
        ]
        plan = build_chunk_plan(
            unit_ids=unit_ids,
            projected_seconds=float(cost["projected_wall_seconds"]),
            timeout_seconds=float(cost["timeout_seconds"]),
            requested_plan=payload.get("chunk_plan"),
        )
        checkpoint_root = output_dir / "checkpoints"
        parts = []
        resume = bool(payload.get("resume_authorized"))
        if str(output_dir).startswith("/models/"):
            from routerinterp.representations.ipr03_r5.campaign import volume_reload

            volume_reload()
        campaign_id = payload.get("campaign_id")
        if campaign_id is not None:
            from routerinterp.representations.ipr03_r5.campaign import (
                bind_campaign_checkpoints,
            )

            bind_campaign_checkpoints(
                output_dir,
                stage="gpu_engineering_validation",
                campaign_id=str(campaign_id),
                invocation_id=str(payload.get("invocation_id") or campaign_id),
                resume=resume,
                continuation=payload.get("assigned_chunk") is not None,
                scientific_binding={
                    "selected_expert_id": (input_authentication or {}).get(
                        "selected_expert_id"
                    ),
                    "direction_sha256": (input_authentication or {}).get(
                        "direction_sha256"
                    ),
                    "evaluation_record_ids": (input_authentication or {}).get(
                        "evaluation_record_ids"
                    ),
                    "unit_ids": unit_ids,
                    "n_controls": n_controls,
                    "doses": doses,
                },
            )
        full_plan = plan
        assigned_chunk = payload.get("assigned_chunk")
        limit = float(cost["timeout_seconds"]) * 0.5
        if (
            float(cost["projected_wall_seconds"]) > limit
            and assigned_chunk is None
            and not all(
                (checkpoint_root / f"{chunk['chunk_id']}.json").is_file()
                for chunk in plan["chunks"]
            )
        ):
            raise PreflightError(
                "GPU runtime projection exceeds 50% timeout for one invocation; "
                "execute bounded chunks as separate assigned invocations. "
                f"chunk plan has {plan['n_chunks']} chunks"
            )
        existing_chunks = [
            chunk["chunk_id"]
            for chunk in full_plan["chunks"]
            if (checkpoint_root / f"{chunk['chunk_id']}.json").is_file()
        ]
        if existing_chunks and not resume:
            assigned_existing = (
                assigned_chunk is not None and str(assigned_chunk) in existing_chunks
            )
            if assigned_chunk is None or assigned_existing:
                raise PreflightError(
                    "GPU campaign checkpoints exist; resume authorization is required"
                )
        if assigned_chunk is not None:
            selected = [
                chunk
                for chunk in plan["chunks"]
                if chunk["chunk_id"] == str(assigned_chunk)
            ]
            if len(selected) != 1:
                raise PreflightError(
                    f"assigned chunk {assigned_chunk!r} is not in plan"
                )
            plan = {**plan, "chunks": selected, "assigned_chunk": assigned_chunk}
        for chunk in (
            full_plan["chunks"] if assigned_chunk is not None else plan["chunks"]
        ):
            if assigned_chunk is not None and chunk["chunk_id"] != str(assigned_chunk):
                saved = checkpoint_root / f"{chunk['chunk_id']}.json"
                if saved.is_file():
                    verify_chunk_checkpoint(saved)
                    parts.append(json.loads(saved.read_text(encoding="utf-8")))
                continue
            chunk_path = checkpoint_root / f"{chunk['chunk_id']}.json"
            if chunk_path.is_file() and (
                resume or payload.get("assigned_chunk") is not None
            ):
                verify_chunk_checkpoint(chunk_path)
                parts.append(json.loads(chunk_path.read_text(encoding="utf-8")))
                continue
            by_dose: dict[int, list[int]] = {}
            for uid in chunk["unit_ids"]:
                _, di, _, pi = uid.split("_")
                by_dose.setdefault(int(di), []).append(int(pi))
            before = int(getattr(model, "n_condition_forwards", 0))
            subparts = []
            for di, prompt_ids in by_dose.items():
                subparts.append(
                    run_p2_engineering_campaign(
                        model,
                        activations=acts,
                        routed_to_expert=routed,
                        token_batches=[batches[pi] for pi in prompt_ids],
                        doses=[doses[di]],
                        n_controls=n_controls,
                        seed=int(payload.get("seed") or 0),
                        enforce_full_grid=False,
                        frozen_direction=(
                            frozen_direction if fixture_model is None else None
                        ),
                        prompt_indices=prompt_ids,
                    )
                )
            part = dict(subparts[0])
            part["p2f1"] = {
                **subparts[0]["p2f1"],
                "doses": [row for sub in subparts for row in sub["p2f1"]["doses"]],
            }
            part["n_engineering_packs"] = sum(
                int(sub["n_engineering_packs"]) for sub in subparts
            )
            part["chunk_forward_start"] = before
            part["chunk_condition_forwards"] = (
                int(getattr(model, "n_condition_forwards", 0)) - before
            )
            write_chunk_checkpoint(
                checkpoint_root,
                chunk_id=str(chunk["chunk_id"]),
                payload=part,
            )
            chunk_path.write_text(
                json.dumps(part, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            chunk_path.with_suffix(".sha256").write_text(
                hashlib.sha256(chunk_path.read_bytes()).hexdigest() + "\n",
                encoding="utf-8",
            )
            parts.append(part)
            if str(output_dir).startswith("/models/"):
                from routerinterp.representations.ipr03_r5.campaign import (
                    persist_if_volume,
                )

                persist_if_volume(output_dir)
        completed_ids = {
            chunk["chunk_id"]
            for chunk in full_plan["chunks"]
            if (checkpoint_root / f"{chunk['chunk_id']}.json").is_file()
        }
        if len(completed_ids) < full_plan["n_chunks"]:
            partial = {
                "ok": True,
                "complete": False,
                "assigned_chunk": assigned_chunk,
                "completed_chunks": sorted(completed_ids),
                "n_chunks": full_plan["n_chunks"],
                "chunk_plan": full_plan,
                "n_engineering_packs": sum(
                    int(part["n_engineering_packs"]) for part in parts
                ),
                "n_condition_forwards": sum(
                    int(part.get("chunk_condition_forwards") or 0) for part in parts
                ),
            }
            partial["run_id"] = payload.get("campaign_id") or payload.get("run_id")
            partial["campaign_id"] = payload.get("campaign_id")
            partial["invocation_id"] = payload.get("invocation_id")
            partial["output_path"] = payload.get("output_path")
            if input_authentication is not None:
                partial["selected_expert_id"] = input_authentication[
                    "selected_expert_id"
                ]
            (output_dir / "chunk_progress.json").write_text(
                json.dumps(partial, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            from routerinterp.representations.ipr03_r4.benchmark import (
                write_artifact_seal,
            )
            from routerinterp.representations.ipr03_r5.campaign import persist_if_volume

            write_artifact_seal(output_dir)
            persist_if_volume(output_dir)
            return partial
        result = _merge_dose_chunks(parts)
        (output_dir / "engineering_result_before_gate_validation.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        if fixture_model is None:
            result["workload_validation"] = validate_complete_p2_workload(result)
        if input_authentication is not None:
            expected_expert = int(input_authentication["selected_expert_id"])
            result["selected_expert_id"] = expected_expert
            result["measurement_expert_consistency"] = verify_measurement_expert(
                result, expected_expert
            )
        result["complete"] = True
        result["chunk_plan"] = full_plan
        result["cost_estimate"] = cost
        result["natural_value_patching"] = natural_value_patching_prep()
        result["min_packs_gate"] = MIN_ENGINEERING_PACKS
        result["min_forwards_gate"] = MIN_CONDITION_FORWARDS
        if input_authentication is not None:
            result["input_authentication"] = {
                key: value
                for key, value in input_authentication.items()
                if key not in {"activations", "routed_to_expert", "token_batches"}
            }
        for row in result["p2f1"]["doses"]:
            archive_path = output_dir / (
                f"prompt_control_archive_dose_{float(row['dose']):g}.json"
            )
            archive_path.write_text(
                json.dumps(
                    {
                        "dose": row["dose"],
                        "prompt_archive": row.get("prompt_archive") or [],
                        "control_archive": row.get("control_archive") or [],
                        "paired_prompt_comparison": row.get("paired_prompt_comparison"),
                    },
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )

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
        summary["run_id"] = payload.get("campaign_id") or payload.get("run_id")
        summary["campaign_id"] = payload.get("campaign_id")
        summary["invocation_id"] = payload.get("invocation_id")
        summary["output_path"] = payload.get("output_path")
        if input_authentication is not None:
            summary["selected_expert_id"] = input_authentication["selected_expert_id"]
            summary["direction_sha256"] = input_authentication["direction_sha256"]
        if (output_dir / "chunk_progress.json").is_file():
            (output_dir / "chunk_progress.json").unlink()
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal

        write_artifact_seal(output_dir)
        if str(output_dir).startswith("/models/"):
            import modal

            modal.Volume.from_name("routerinterp-models").commit()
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
