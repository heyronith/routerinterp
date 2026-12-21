"""CPU analysis worker — R4 production path (integrity, parallel, mandatory F-N2)."""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.infrastructure import (
    load_checkpoint_manifest,
    project_runtime,
    write_chunk_checkpoint,
)
from routerinterp.representations.ipr03_r2.authorization import cpu_analysis_permitted
from routerinterp.representations.ipr03_r2.cost_model import (
    estimate_cpu_analysis_cost_for_workload,
)
from routerinterp.representations.ipr03_r2.nine_contrast import (
    freeze_direction_exports,
    run_nine_contrast_pipeline,
)
from routerinterp.representations.ipr03_r2.spec import TASK_ID
from routerinterp.representations.ipr03_r3.spec import REQUIRED_CONTRASTS
from routerinterp.representations.ipr03_r4.chunking import build_chunk_plan
from routerinterp.representations.ipr03_r4.integrity import (  # noqa: F401 — test/API re-export
    verify_input_integrity,
)
from routerinterp.representations.ipr03_r4.locks import (
    build_artifact_lock,
    enforce_methodology_lock,
    write_artifact_lock,
)
from routerinterp.representations.ipr03_r4.natural_contrasts import (
    compute_natural_contrasts,
)
from routerinterp.representations.ipr03_r4.spec import (
    DEFAULT_MAX_WORKERS,
    N_BOOTSTRAP_DEFAULT,
    N_PERMUTATIONS_DEFAULT,
)
from routerinterp.representations.t011_r1.spec import N_BOOTSTRAP

_REFERENCE_PIPELINE = run_nine_contrast_pipeline


def _packaged_production_inputs() -> dict[str, Any]:
    """Load the validated benchmark discovery packaging and bind its manifest."""
    from routerinterp.representations.ipr03_r4.benchmark import (
        load_authenticated_discovery,
    )
    from routerinterp.representations.ipr03_r4.integrity import (
        build_committed_manifest,
        committed_evidence_digest,
    )

    data = load_authenticated_discovery()
    manifest = build_committed_manifest(
        data["records"],
        data["texts"],
        data["features_by_iter"],
        input_mode="production",
    )
    manifest["committed_evidence_sha256"] = committed_evidence_digest()
    return {
        "records": data["records"],
        "texts": data["texts"],
        "topics": data["topics"],
        "lengths": data["lengths"],
        "features_by_iter": data["features_by_iter"],
        "committed_manifest": manifest,
        "input_mode": "production",
        "input_packaging": "ipr03_r4_2_validated_benchmark_inputs",
    }


def _merge_pipeline_chunks(parts: list[dict[str, Any]]) -> dict[str, Any]:
    if not parts:
        raise PreflightError("CPU analysis produced no chunk outputs")
    merged = dict(parts[0])
    contrasts: dict[str, Any] = {}
    iterations: set[int] = set()
    for part in parts:
        for contrast, by_iter in (part.get("contrasts") or {}).items():
            contrasts.setdefault(contrast, {}).update(by_iter)
        iterations.update(int(x) for x in part.get("iterations") or [])
    merged["contrasts"] = contrasts
    merged["iterations"] = sorted(iterations)
    from routerinterp.representations.ipr03_r1.analysis_cpu import (
        apply_claim_narrowing,
        direction_cosine_matrix,
    )

    sel = str(merged.get("selected_iteration"))
    directions: dict[str, np.ndarray] = {}
    for construct, contrast in (
        ("desperation", "desperation_versus_other_affect"),
        ("relaxation", "relaxation_versus_other_affect"),
        ("calmness", "calmness_versus_other_affect"),
        ("frustration", "frustration_versus_other_affect"),
        ("anxiety", "anxiety_versus_other_affect"),
        ("fear", "fear_versus_other_affect"),
    ):
        block = contrasts.get(contrast, {}).get(sel)
        if block and block.get("ok"):
            directions[construct] = np.asarray(
                block["residualized_direction"]["steering_vector"], dtype=np.float64
            )
    cosine_mat = (
        direction_cosine_matrix(directions)
        if directions
        else {"ok": True, "matrix": {}, "secondary_t013_target": None}
    )
    secondary = cosine_mat.get("secondary_t013_target")
    if secondary and "desperation" in directions and "relaxation" in directions:
        d = directions["desperation"]
        r = directions["relaxation"]
        orth = d - float(np.dot(d, r)) * r
        nrm = float(np.linalg.norm(orth))
        if nrm > 0:
            orth = orth / nrm
        cosine_mat["secondary_t013_target"] = {
            **secondary,
            "vector": orth.tolist(),
            "norm": nrm,
        }

    def _pick(contrast: str) -> dict[str, Any]:
        block = contrasts.get(contrast, {}).get(sel) or {}
        resid = block.get("residualized_direction") or {}
        return {
            "meets_ac12_ci_rule": resid.get("meets_ac12_ci_rule"),
            "permutation_p": resid.get("permutation_p", 1.0),
        }

    merged["claim_narrowing"] = apply_claim_narrowing(
        residualized_results={
            "relaxation_versus_calmness": _pick("relaxation_versus_calmness"),
            "desperation_versus_frustration": _pick("desperation_versus_frustration"),
            "desperation_versus_anxiety": _pick("desperation_versus_anxiety"),
        }
    )
    merged["direction_cosine_matrix"] = cosine_mat
    merged["parallel_execution"] = bool(
        any(part.get("parallel_execution") for part in parts)
    )
    return merged


def cpu_analysis_worker(
    payload: dict[str, Any],
    *,
    fixture_inputs: bool = False,
) -> dict[str, Any]:
    output_dir = Path(str(payload.get("output_dir") or "/tmp/ipr03_r4_cpu"))
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = output_dir / "failures"
    try:
        if not fixture_inputs:
            from routerinterp.representations.ipr03_r5.production_authorization import (
                require_first_production_chunk_authorized,
            )

            require_first_production_chunk_authorized(payload)
            execution_git_sha = str(payload.get("execution_git_sha") or "")
            if len(execution_git_sha) != 40 or any(
                ch not in "0123456789abcdef" for ch in execution_git_sha
            ):
                raise PreflightError(
                    "production analysis requires the exact execution git SHA"
                )
        elif not cpu_analysis_permitted():
            raise PreflightError(
                "IPR-03 CPU analysis worker refused: authorization flags not set"
            )
        if payload.get("natural_contrast_summaries") is not None:
            raise PreflightError(
                "refusing caller-supplied natural_contrast_summaries; "
                "natural contrasts are computed from authenticated traces"
            )
        if (
            "require_runtime_gate" in payload
            and payload.get("require_runtime_gate") is False
        ):
            raise PreflightError("production runtime gate cannot be disabled")
        if not fixture_inputs and "records" not in payload:
            payload = {**payload, **_packaged_production_inputs()}
        integrity = verify_input_integrity(payload, fixture_inputs=fixture_inputs)
        lock_path = payload.get("fn2_lock_path")
        if not lock_path:
            raise PreflightError("F-N2 methodology lock path is mandatory")
        lock_enforce = enforce_methodology_lock(Path(str(lock_path)))

        features_by_iter = {
            int(k): np.asarray(v, dtype=np.float64)
            for k, v in payload["features_by_iter"].items()
        }
        lengths = payload.get("lengths")
        lengths_arr = (
            np.asarray(lengths, dtype=np.float64) if lengths is not None else None
        )
        n_perm = int(payload.get("n_permutations") or N_PERMUTATIONS_DEFAULT)
        if payload.get("n_bootstrap") is None:
            n_boot = int(N_BOOTSTRAP)
        else:
            n_boot = int(payload["n_bootstrap"])
        # Default pin identity (AT5d)
        if payload.get("n_bootstrap") is None:
            assert n_boot == N_BOOTSTRAP or n_boot == N_BOOTSTRAP_DEFAULT
        if not fixture_inputs:
            if n_boot != int(N_BOOTSTRAP_DEFAULT):
                raise PreflightError(
                    f"production bootstrap count {n_boot} != {N_BOOTSTRAP_DEFAULT}"
                )
            if n_perm < int(N_PERMUTATIONS_DEFAULT):
                raise PreflightError(
                    f"production permutation count {n_perm} < {N_PERMUTATIONS_DEFAULT}"
                )

        selected_iteration = payload.get("selected_iteration")
        if selected_iteration is None:
            raise PreflightError("selected_iteration is required")
        selected_iteration = int(selected_iteration)

        checkpoint_root = output_dir / "checkpoints"
        resume = bool(payload.get("resume_authorized"))
        if str(output_dir).startswith("/models/"):
            from routerinterp.representations.ipr03_r5.campaign import volume_reload

            volume_reload()
        if payload.get("campaign_id") is not None:
            from routerinterp.representations.ipr03_r5.campaign import (
                bind_campaign_checkpoints,
            )

            bind_campaign_checkpoints(
                output_dir,
                stage="cpu_statistical_analysis",
                campaign_id=str(payload["campaign_id"]),
                invocation_id=str(
                    payload.get("invocation_id") or payload["campaign_id"]
                ),
                resume=resume,
                scientific_binding={
                    "n_bootstrap": n_boot,
                    "n_permutations": n_perm,
                    "selected_iteration": selected_iteration,
                    **(
                        {"execution_git_sha": payload.get("execution_git_sha")}
                        if not fixture_inputs
                        else {}
                    ),
                },
            )
        max_workers = int(payload.get("max_workers") or DEFAULT_MAX_WORKERS)

        measured_nested = payload.get("measured_seconds_per_nested_unit")
        measured_perm = payload.get("measured_seconds_per_perm")
        runtime_measurement = None
        measure_first_chunk = False
        if not fixture_inputs:
            if measured_nested is not None or measured_perm is not None:
                raise PreflightError(
                    "caller-supplied CPU timing rates are refused for production"
                )
            from routerinterp.representations.ipr03_r5.costs import (
                cpu_component_estimate,
            )

            cost = cpu_component_estimate(
                n_bootstrap=n_boot,
                n_permutations=n_perm,
                parallel_workers=max_workers,
            )
            from routerinterp.representations.ipr03_r5.aggregation import (
                input_binding as _input_binding,
            )
            from routerinterp.representations.ipr03_r5.runtime_measurement import (
                load_runtime_measurement,
            )

            if payload.get("selected_iteration") is None:
                raise PreflightError("selected_iteration is required")
            preliminary_binding = _input_binding(
                records=list(payload["records"]),
                texts=list(payload["texts"]),
                features_by_iter=features_by_iter,
                n_bootstrap=n_boot,
                n_permutations=n_perm,
                selected_iteration=int(payload["selected_iteration"]),
            )
            runtime_measurement = load_runtime_measurement(
                output_dir,
                binding_sha256=preliminary_binding["binding_sha256"],
            )
            if runtime_measurement is None:
                from routerinterp.representations.ipr03_r5.aggregation import (
                    frozen_unit_ids,
                )
                from routerinterp.representations.ipr03_r5.runtime_measurement import (
                    load_unit_timing,
                )

                sidecar = load_unit_timing(
                    output_dir / "checkpoints",
                    unit_id=frozen_unit_ids()[0],
                    binding_sha256=preliminary_binding["binding_sha256"],
                )
                if sidecar is not None:
                    runtime_measurement = {
                        **sidecar,
                        "source": "completed-unit timing stored alongside checkpoint",
                        "seconds_per_unit": float(sidecar["seconds"]),
                        "unit_timings": [sidecar],
                        "recovered_from_unit_timing": True,
                    }
                    recovered_path = output_dir / "production_runtime_measurement.json"
                    recovered_path.write_text(
                        json.dumps(runtime_measurement, indent=2, sort_keys=True)
                        + "\n",
                        encoding="utf-8",
                    )
            if runtime_measurement is not None:
                if (
                    int(runtime_measurement["n_bootstrap"]) != n_boot
                    or int(runtime_measurement["n_permutations"]) != n_perm
                ):
                    raise PreflightError(
                        "production runtime measurement uses different "
                        "statistical settings"
                    )
                per_unit = float(runtime_measurement["seconds_per_unit"])
                serial = per_unit * int(cost["n_units"])
                # Production units run sequentially so each completed unit is
                # checkpointed and committed before the next unit starts.
                speedup = 1.0
                cost = {
                    **cost,
                    "projected_wall_seconds": serial,
                    "projected_serial_seconds": serial,
                    "seconds_per_unit": per_unit,
                    "runtime_measurement": runtime_measurement,
                    "status": "estimated_from_first_production_chunk",
                    "calibration_required": False,
                    "parallel_speedup": speedup,
                }
            elif payload.get("assigned_chunk") == "chunk_0000":
                measure_first_chunk = True
                cost = {
                    **cost,
                    "status": "runtime_measurement_in_first_production_chunk",
                    "standalone_calibration": "cancelled",
                }
            else:
                raise PreflightError(
                    "production CPU analysis requires the runtime measurement "
                    "from the first production-analysis chunk chunk_0000; "
                    "standalone production-statistics calibration is cancelled"
                )
            cost["ok"] = True
        else:
            if measured_nested is None or measured_perm is None:
                raise PreflightError(
                    "runtime gate requires measured_seconds_per_nested_unit and "
                    "measured_seconds_per_perm from target-hardware benchmark "
                    "(no fixture bypass)"
                )
            cost = estimate_cpu_analysis_cost_for_workload(
                n_contrasts=len(REQUIRED_CONTRASTS),
                n_iterations=len(features_by_iter),
                n_permutations=n_perm,
                n_bootstrap=n_boot,
                n_records=integrity["n_records"],
                measured_seconds_per_nested_unit=measured_nested,
                measured_seconds_per_perm=measured_perm,
                parallel_workers=max_workers if max_workers > 1 else 1,
            )
        timeout = float(payload.get("timeout_seconds") or 7200.0)
        if not fixture_inputs and timeout > 7200.0:
            raise PreflightError("production CPU timeout cannot exceed 7200 seconds")
        if measure_first_chunk:
            proj = {
                "ok": True,
                "status": "first chunk measures runtime within the worker timeout",
                "timeout_seconds": timeout,
            }
        else:
            proj = project_runtime(
                seconds_per_unit=1.0,
                n_units=int(max(1, round(float(cost["projected_wall_seconds"])))),
                timeout_seconds=timeout,
            )
        unit_ids = [
            f"{contrast}__iter_{it}"
            for contrast in REQUIRED_CONTRASTS
            for it in sorted(features_by_iter)
        ]
        from routerinterp.representations.ipr03_r5.aggregation import (
            aggregate_complete_workload,
            bind_chunk_checkpoint,
            bind_unit_checkpoint,
            initialize_binding,
            input_binding,
            require_frozen_workload,
            verify_unit_checkpoint,
        )

        if not fixture_inputs:
            unit_ids = require_frozen_workload(
                contrasts=tuple(REQUIRED_CONTRASTS),
                iterations=tuple(sorted(features_by_iter)),
                n_bootstrap=n_boot,
                n_permutations=n_perm,
            )
        binding = input_binding(
            records=list(payload["records"]),
            texts=list(payload["texts"]),
            features_by_iter=features_by_iter,
            n_bootstrap=n_boot,
            n_permutations=n_perm,
            selected_iteration=selected_iteration,
        )
        if measure_first_chunk:
            from routerinterp.representations.ipr03_r1.spec import (
                RUNTIME_TIMEOUT_FRACTION_MAX,
            )
            from routerinterp.representations.ipr03_r5.runtime_measurement import (
                first_chunk_plan,
            )

            if payload.get("chunk_plan") is not None:
                raise PreflightError(
                    "the first production chunk uses the fixed measurement plan"
                )
            chunk_plan = first_chunk_plan(
                unit_ids,
                timeout_seconds=timeout,
                limit_fraction=float(RUNTIME_TIMEOUT_FRACTION_MAX),
            )
        elif runtime_measurement is not None:
            from routerinterp.representations.ipr03_r1.spec import (
                RUNTIME_TIMEOUT_FRACTION_MAX,
            )
            from routerinterp.representations.ipr03_r5.runtime_measurement import (
                measured_chunk_plan,
            )

            if payload.get("chunk_plan") is not None:
                raise PreflightError(
                    "production chunks follow the plan derived from the "
                    "first-chunk runtime measurement"
                )
            if payload.get("assigned_chunk") is None:
                raise PreflightError(
                    "production CPU analysis executes one assigned bounded chunk "
                    "per invocation"
                )
            chunk_plan = measured_chunk_plan(
                unit_ids,
                seconds_per_unit=float(runtime_measurement["seconds_per_unit"]),
                timeout_seconds=timeout,
                limit_fraction=float(RUNTIME_TIMEOUT_FRACTION_MAX),
            )
        else:
            chunk_plan = build_chunk_plan(
                unit_ids=unit_ids,
                projected_seconds=float(cost["projected_wall_seconds"]) * max_workers,
                timeout_seconds=timeout,
                requested_plan=payload.get("chunk_plan"),
            )
        # Each bounded chunk is executed through the checkpointed pipeline.
        # A chunk that would exceed the limit is rejected by build_chunk_plan.
        full_chunk_plan = chunk_plan
        assigned_chunk = payload.get("assigned_chunk")
        if not proj["ok"] and assigned_chunk is None:
            raise PreflightError(
                "runtime projection exceeds 50% timeout for one invocation: "
                f"{proj}; execute bounded chunks as separate assigned invocations"
            )
        if assigned_chunk is not None:
            selected = [
                chunk
                for chunk in chunk_plan["chunks"]
                if chunk["chunk_id"] == str(assigned_chunk)
            ]
            if len(selected) != 1:
                raise PreflightError(
                    f"assigned chunk {assigned_chunk!r} is not in plan"
                )
            chunk_plan = {
                **chunk_plan,
                "chunks": selected,
                "assigned_chunk": assigned_chunk,
            }

        write_chunk_checkpoint(
            checkpoint_root,
            chunk_id="__start__",
            payload={"ok": True, "integrity": integrity, "cost": cost},
        )
        from concurrent.futures import ProcessPoolExecutor

        from routerinterp.representations.ipr03_r5.aggregation import load_bindings
        from routerinterp.representations.ipr03_r5.cpu_units import execute_cpu_unit

        initialize_binding(checkpoint_root, binding)
        existing_bindings = load_bindings(checkpoint_root).get("units") or {}
        if existing_bindings and not resume:
            raise PreflightError(
                "checkpoint resume requires explicit authorization flag"
            )
        for uid in existing_bindings:
            if (checkpoint_root / f"chunk_{uid}.json").is_file():
                verify_unit_checkpoint(checkpoint_root, uid, binding=binding)
        if not fixture_inputs and resume:
            for uid in unit_ids:
                if uid in existing_bindings:
                    continue
                if not (checkpoint_root / f"chunk_{uid}.json").is_file():
                    continue
                saved_unit = json.loads(
                    (checkpoint_root / f"chunk_{uid}.json").read_text(encoding="utf-8")
                )
                if isinstance(saved_unit, dict) and saved_unit.get("ok"):
                    bind_unit_checkpoint(checkpoint_root, unit_id=uid, binding=binding)
            existing_bindings = load_bindings(checkpoint_root).get("units") or {}

        chunk_outputs: list[dict[str, Any]] = []
        executed = 0

        def _unit_args(uid: str, allow_resume: bool) -> dict[str, Any]:
            contrast, it_text = uid.rsplit("__iter_", 1)
            return {
                "contrast": contrast,
                "iteration": int(it_text),
                "features_by_iter": features_by_iter,
                "records": list(payload["records"]),
                "texts": list(payload["texts"]),
                "topics": list(payload["topics"]),
                "lengths": lengths_arr,
                "n_bootstrap": n_boot,
                "n_permutations": n_perm,
                "checkpoint_root": checkpoint_root,
                "resume_authorized": True,
                "selected_iteration": selected_iteration,
            }

        import time as _time

        from routerinterp.representations.ipr03_r1.spec import (
            RUNTIME_TIMEOUT_FRACTION_MAX as _LIMIT_FRACTION,
        )

        invocation_started = _time.perf_counter()
        unit_timings: list[dict[str, Any]] = []
        stopped_for_timeout = False
        chunk_limit = timeout * float(_LIMIT_FRACTION)

        for chunk in chunk_plan["chunks"]:
            allow_resume = resume or executed > 0
            workers = max(1, min(max_workers, len(chunk["unit_ids"])))
            arguments = [_unit_args(uid, allow_resume) for uid in chunk["unit_ids"]]
            completed_in_chunk: list[str] = []
            if not fixture_inputs and run_nine_contrast_pipeline is _REFERENCE_PIPELINE:
                outputs = []
                measured_unit = (
                    float(runtime_measurement["seconds_per_unit"])
                    if runtime_measurement is not None
                    else None
                )
                for uid, item in zip(chunk["unit_ids"], arguments, strict=True):
                    elapsed = _time.perf_counter() - invocation_started
                    if (
                        measured_unit is not None
                        and completed_in_chunk
                        and elapsed + measured_unit > chunk_limit
                    ):
                        stopped_for_timeout = True
                        break
                    if (
                        uid in existing_bindings
                        and (checkpoint_root / f"chunk_{uid}.json").is_file()
                    ):
                        outputs.append(
                            verify_unit_checkpoint(
                                checkpoint_root, uid, binding=binding
                            )
                        )
                        completed_in_chunk.append(uid)
                        continue
                    unit_started = _time.perf_counter()
                    output = execute_cpu_unit(item)
                    duration = _time.perf_counter() - unit_started
                    outputs.append(output)
                    checkpoint_file = checkpoint_root / f"chunk_{uid}.json"
                    if checkpoint_file.is_file():
                        checkpoint_payload = json.loads(
                            checkpoint_file.read_text(encoding="utf-8")
                        )
                        checkpoint_payload["execution_git_sha"] = payload.get(
                            "execution_git_sha"
                        )
                        checkpoint_payload["invocation_id"] = payload.get(
                            "invocation_id"
                        )
                        checkpoint_payload["campaign_id"] = payload.get("campaign_id")
                        checkpoint_file.write_text(
                            json.dumps(
                                checkpoint_payload,
                                indent=2,
                                sort_keys=True,
                                default=str,
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                    from routerinterp.representations.ipr03_r5 import (
                        runtime_measurement as timing_module,
                    )

                    write_unit_timing = timing_module.write_unit_timing

                    timing_record = write_unit_timing(
                        checkpoint_root,
                        unit_id=uid,
                        seconds=duration,
                        n_bootstrap=n_boot,
                        n_permutations=n_perm,
                        binding_sha256=binding["binding_sha256"],
                        execution_git_sha=payload.get("execution_git_sha"),
                        invocation_id=payload.get("invocation_id"),
                        campaign_id=payload.get("campaign_id"),
                    )
                    bind_unit_checkpoint(checkpoint_root, unit_id=uid, binding=binding)
                    completed_in_chunk.append(uid)
                    unit_timings.append(
                        {
                            "unit_id": uid,
                            "seconds": duration,
                            "n_bootstrap": n_boot,
                            "n_permutations": n_perm,
                            "checkpoint_sha256": timing_record["checkpoint_sha256"],
                            "timing_path": f"checkpoints/chunk_{uid}.timing.json",
                            "execution_git_sha": payload.get("execution_git_sha"),
                        }
                    )
                    if measured_unit is None:
                        measured_unit = duration
                    if str(output_dir).startswith("/models/"):
                        from routerinterp.representations.ipr03_r5.campaign import (
                            persist_if_volume,
                        )

                        persist_if_volume(output_dir)
            elif run_nine_contrast_pipeline is not _REFERENCE_PIPELINE:
                outputs = [
                    run_nine_contrast_pipeline(
                        features_by_iter=item["features_by_iter"],
                        records=item["records"],
                        texts=item["texts"],
                        topics=item["topics"],
                        lengths=item["lengths"],
                        iterations=(item["iteration"],),
                        n_bootstrap=item["n_bootstrap"],
                        n_permutations=item["n_permutations"],
                        checkpoint_root=item["checkpoint_root"],
                        resume_authorized=True,
                        selected_iteration=item["selected_iteration"],
                        max_workers=1,
                        contrasts=(item["contrast"],),
                    )
                    for item in arguments
                ]
            elif workers == 1:
                outputs = [execute_cpu_unit(item) for item in arguments]
            else:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    outputs = list(pool.map(execute_cpu_unit, arguments))
                for out in outputs:
                    out["parallel_execution"] = True
            chunk_outputs.extend(outputs)
            executed += len(outputs)
            if not fixture_inputs and run_nine_contrast_pipeline is _REFERENCE_PIPELINE:
                if list(completed_in_chunk) == list(chunk["unit_ids"]):
                    bind_chunk_checkpoint(
                        checkpoint_root,
                        chunk_id=str(chunk["chunk_id"]),
                        unit_ids=list(chunk["unit_ids"]),
                        binding=binding,
                    )
                if measure_first_chunk and unit_timings:
                    from routerinterp.representations.ipr03_r5 import (
                        runtime_measurement as measurement_module,
                    )

                    write_runtime_measurement = (
                        measurement_module.write_runtime_measurement
                    )

                    write_runtime_measurement(
                        output_dir,
                        binding_sha256=binding["binding_sha256"],
                        unit_timings=unit_timings,
                        n_bootstrap=n_boot,
                        n_permutations=n_perm,
                        timeout_seconds=timeout,
                        limit_fraction=float(_LIMIT_FRACTION),
                        invocation_id=payload.get("invocation_id"),
                        campaign_id=payload.get("campaign_id"),
                        execution_git_sha=payload.get("execution_git_sha"),
                    )
            else:
                for uid in chunk["unit_ids"]:
                    bind_unit_checkpoint(checkpoint_root, unit_id=uid, binding=binding)
                bind_chunk_checkpoint(
                    checkpoint_root,
                    chunk_id=str(chunk["chunk_id"]),
                    unit_ids=list(chunk["unit_ids"]),
                    binding=binding,
                )
            if str(output_dir).startswith("/models/"):
                from routerinterp.representations.ipr03_r5.campaign import (
                    persist_if_volume,
                )

                persist_if_volume(output_dir)

        aggregation = aggregate_complete_workload(
            checkpoint_root,
            binding=binding,
            expected_unit_ids=unit_ids,
            expected_chunk_ids=(
                None
                if not fixture_inputs
                else [str(chunk["chunk_id"]) for chunk in full_chunk_plan["chunks"]]
            ),
            require_complete=False,
        )
        if not aggregation["complete"]:
            partial = {
                "ok": True,
                "complete": False,
                "assigned_chunk": assigned_chunk,
                "missing_unit_ids": aggregation["missing_unit_ids"],
                "missing_chunk_ids": aggregation["missing_chunk_ids"],
                "completed_unit_ids": aggregation["completed_unit_ids"],
                "direction_export": False,
                "artifact_lock": False,
                "chunk_plan": full_chunk_plan,
                "binding_sha256": binding["binding_sha256"],
                "status": "incomplete_workload_not_exported_or_locked",
                "stopped_for_timeout_safeguard": stopped_for_timeout,
                "runtime_measurement": (
                    json.loads(
                        (output_dir / "production_runtime_measurement.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    if (output_dir / "production_runtime_measurement.json").is_file()
                    else None
                ),
                "completed_statistical_computations_preserved": True,
            }
            partial["run_id"] = payload.get("campaign_id") or payload.get("run_id")
            partial["campaign_id"] = payload.get("campaign_id")
            partial["invocation_id"] = payload.get("invocation_id")
            partial["output_path"] = payload.get("output_path")
            partial["execution_git_sha"] = payload.get("execution_git_sha")
            (output_dir / "chunk_progress.json").write_text(
                json.dumps(partial, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            from routerinterp.representations.ipr03_r4.benchmark import (
                write_artifact_seal,
            )

            write_artifact_seal(output_dir)
            if str(output_dir).startswith("/models/"):
                from routerinterp.representations.ipr03_r5.campaign import (
                    persist_if_volume,
                )

                persist_if_volume(output_dir)
            return partial

        aggregated_parts = []
        grouped: dict[str, dict[str, Any]] = {}
        for uid, unit_payload in aggregation["units"].items():
            contrast, it_text = uid.rsplit("__iter_", 1)
            grouped.setdefault(contrast, {})[it_text] = unit_payload
        provenance_source = chunk_outputs[0] if chunk_outputs else {}
        if not provenance_source.get("session_provenance"):
            from routerinterp.representations.ipr03_r2.nine_contrast import (
                audit_session_provenance,
            )

            provenance_source = {
                "session_provenance": audit_session_provenance(list(payload["records"]))
            }
        aggregated_parts.append(
            {
                "contrasts": grouped,
                "iterations": sorted(features_by_iter),
                "selected_iteration": selected_iteration,
                "session_provenance": provenance_source.get("session_provenance"),
                "parallel_execution": max_workers > 1,
            }
        )
        pipeline = _merge_pipeline_chunks(aggregated_parts)
        pipeline["aggregation"] = {
            "complete": True,
            "n_units": aggregation["n_units"],
            "binding_sha256": binding["binding_sha256"],
            "n_chunks": aggregation["n_chunks"],
        }
        if not (pipeline.get("session_provenance") or {}).get("eligible", False):
            raise PreflightError("session provenance is ineligible for analysis")
        for contrast, by_iter in (pipeline.get("contrasts") or {}).items():
            for it, block in by_iter.items():
                if block.get("reason") == "session_provenance_ineligible":
                    raise PreflightError(
                        f"session provenance ineligible for {contrast} iteration {it}"
                    )
        frozen = freeze_direction_exports(
            pipeline,
            output_dir=output_dir / "directions",
            lexical_features=features_by_iter.get(
                selected_iteration, features_by_iter[sorted(features_by_iter)[0]]
            ),
            lexical_texts=list(payload["texts"]),
            lexical_labels=None,
            records=list(payload["records"]),
            lexical_features_by_iter=features_by_iter,
            lexical_topics=list(payload["topics"]),
            production_lexical=not fixture_inputs,
        )
        trace_dir = payload.get("routing_trace_dir")
        if not fixture_inputs and trace_dir is None:
            volume_traces = Path("/models/t012/T012-B-routing-extraction-pilot")
            if volume_traces.is_dir():
                trace_dir = volume_traces
        natural = compute_natural_contrasts(
            list(payload["records"]),
            list(payload["texts"]),
            fixture_inputs=fixture_inputs,
            trace_dir=trace_dir,
            intervention_iteration=selected_iteration,
        )
        artifact = build_artifact_lock(
            methodology_lock_sha256=lock_enforce["lock_sha256"],
            direction_exports=frozen,
            lexical_ensembles=frozen.get("lexical_controls") or {},
            natural_contrast_summaries=natural,
        )
        write_artifact_lock(output_dir / "artifact_lock.json", artifact)

        summary = {
            "ok": True,
            "task": TASK_ID,
            "integrity": integrity,
            "runtime_projection": proj,
            "cost_estimate": cost,
            "n_contrasts": len(pipeline.get("contrasts") or {}),
            "n_bootstrap": n_boot,
            "selected_iteration": selected_iteration,
            "max_workers": max_workers,
            "chunk_plan": chunk_plan,
            "natural_contrasts": natural,
            "claim_narrowing": pipeline.get("claim_narrowing"),
            "direction_exports": frozen,
            "artifact_lock_sha256": artifact["artifact_lock_sha256"],
            "methodology_lock_sha256": lock_enforce["lock_sha256"],
            "checkpoint_manifest": load_checkpoint_manifest(checkpoint_root),
            "termination_checked": False,
            "verified_termination": False,
            "note": "verified_termination requires launcher stop_and_verify",
        }
        (output_dir / "pipeline.json").write_text(
            json.dumps(pipeline, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        summary["complete"] = True
        summary["run_id"] = payload.get("campaign_id") or payload.get("run_id")
        summary["campaign_id"] = payload.get("campaign_id")
        summary["invocation_id"] = payload.get("invocation_id")
        summary["output_path"] = payload.get("output_path")
        summary["execution_git_sha"] = payload.get("execution_git_sha")
        if (output_dir / "chunk_progress.json").is_file():
            (output_dir / "chunk_progress.json").unlink()
        summary["parallel_backend"] = "ProcessPoolExecutor"
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal

        write_artifact_seal(output_dir)
        if str(output_dir).startswith("/models/"):
            try:
                import modal

                modal.Volume.from_name("routerinterp-models").commit()
            except Exception:  # noqa: BLE001
                pass
        return summary
    except Exception as exc:  # noqa: BLE001
        failure_dir.mkdir(parents=True, exist_ok=True)
        evidence = {
            "ok": False,
            "task": TASK_ID,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "traceback": traceback.format_exc(),
            "execution_git_sha": payload.get("execution_git_sha"),
            "campaign_id": payload.get("campaign_id"),
            "invocation_id": payload.get("invocation_id"),
        }
        (failure_dir / "worker_failure.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise
