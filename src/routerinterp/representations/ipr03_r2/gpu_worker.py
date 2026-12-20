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
from routerinterp.representations.ipr03_r1.infrastructure import write_chunk_checkpoint
from routerinterp.representations.ipr03_r2.authorization import (
    gpu_engineering_permitted,
)
from routerinterp.representations.ipr03_r2.cost_model import (
    estimate_gpu_engineering_cost,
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
        ci_low, ci_high = mean_e - 1.96 * se, mean_e + 1.96 * se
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
                "paired_prompt_comparison": paired_prompt_comparison(
                    effects,
                    [match.get("control_effects_B_minus_C") or [] for match in matches],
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
    merged["p2f1"] = {**parts[0]["p2f1"], "doses": rows, "n_doses": len(rows)}
    merged["p2f2"] = {
        "gate": "P2-F2",
        "realizations": [r["realized"] for r in rows],
    }
    return merged


def gpu_engineering_worker(
    payload: dict[str, Any],
    *,
    fixture_model: Any | None = None,
) -> dict[str, Any]:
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
                iteration = int(getattr(model, "intervention_iteration", 0))
                production_payload["activations"] = discovery["features_by_iter"][
                    iteration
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
                intervention_iteration=int(getattr(model, "intervention_iteration", 0)),
            )
            acts = np.asarray(input_authentication["activations"], dtype=np.float64)
            routed = np.asarray(input_authentication["routed_to_expert"])
            token_batches = input_authentication["token_batches"]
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
                    parts.append(json.loads(saved.read_text(encoding="utf-8")))
                continue
            chunk_path = checkpoint_root / f"{chunk['chunk_id']}.json"
            if resume and chunk_path.is_file():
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
            parts.append(part)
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
            (output_dir / "chunk_progress.json").write_text(
                json.dumps(partial, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            return partial
        result = _merge_dose_chunks(parts)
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
        summary["run_id"] = payload.get("run_id")
        summary["output_path"] = payload.get("output_path")
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal

        write_artifact_seal(output_dir)
        if str(output_dir).startswith("/models/"):
            try:
                import modal

                modal.Volume.from_name("routerinterp-models").commit()
            except Exception:  # noqa: BLE001
                pass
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
