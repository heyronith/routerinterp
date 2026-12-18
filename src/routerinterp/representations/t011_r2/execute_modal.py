"""T011-R2 production Modal extraction (Path-C; fail-closed without auth).

Implements the real session extraction body, Path-C adapter against the T010
artifact schema, independent process lifecycles, checkpointing, and the
authorized launcher seam. Paid launch remains refused while
``GPU_EXECUTION_AUTHORIZED`` is false.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.representations.t011_r2.activations import (
    ActivationSchemaError,
    activations_from_extract_artifact,
    assert_activation_tensor,
    assert_geometry_pins,
)
from routerinterp.representations.t011_r2.authorization import (
    build_auth_payload,
    paid_execution_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.budget import (
    require_zero_budget_or_authorized,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
    verify_artifact_text_hash,
)
from routerinterp.representations.t011_r2.pins import (
    expected_runtime_identity,
    verify_observed_runtime_properties,
    verify_runtime_identity,
)
from routerinterp.representations.t011_r2.safeguards import (
    CancelToken,
    IncrementalVolumePersistence,
    activation_sha256,
    assert_cumulative_budget,
    bind_checkpoint_identity,
    estimate_pilot_expenditure,
    load_session_checkpoint,
    production_resource_spec,
    require_single_use_function_kwargs,
    write_session_checkpoint,
)
from routerinterp.representations.t011_r2.session_lifecycle import (
    assert_independent_lifecycles,
    build_session_launch_plans,
)
from routerinterp.representations.t011_r2.spec import (
    AGGREGATE_WATCHDOG_SECONDS,
    EXTRACTION_PINS,
    EXTRACTOR_KIND_MOCK,
    EXTRACTOR_KIND_PATH_C_REMOTE,
    N_ITERATIONS,
    PAID_EXECUTE_ENV,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    REQUIRED_MODEL_DIM,
    RUN_ID_SESSION_A,
    RUN_ID_SESSION_B,
    TASK_ID,
)

ExtractFn = Callable[[dict[str, Any], str], dict[str, Any] | np.ndarray]


def build_modal_function_kwargs() -> dict[str, Any]:
    kwargs = function_kwargs_from_spec(production_resource_spec())
    kwargs["image_id"] = EXTRACTION_PINS["pinned_image_id"]
    require_single_use_function_kwargs(kwargs)
    return kwargs


def _collector_lifecycle_identity(
    lifecycle_meta: dict[str, Any],
) -> dict[str, Any]:
    """Collect container / host / process identity for independence gates."""
    import socket
    import time

    container_id = (
        lifecycle_meta.get("container_id")
        or os.environ.get("MODAL_TASK_ID")
        or os.environ.get("HOSTNAME")
        or f"local-{socket.gethostname()}-{os.getpid()}"
    )
    return {
        "container_id": str(container_id),
        "hostname": str(
            lifecycle_meta.get("hostname")
            or os.environ.get("HOSTNAME")
            or socket.gethostname()
        ),
        "pid": int(lifecycle_meta.get("pid") or os.getpid()),
        "boot_time_unix": float(lifecycle_meta.get("boot_time_unix") or time.time()),
        "cuda_device_uuid": lifecycle_meta.get("cuda_device_uuid")
        or os.environ.get("CUDA_DEVICE_UUID"),
        "model_init_id": lifecycle_meta.get("model_init_id") or f"init-{os.getpid()}",
    }


def preflight_modal_extraction(
    *,
    projected_usd: Any,
    runtime_identity: dict[str, Any] | None = None,
    git_commit_sha: str | None = None,
    working_tree: str | None = None,
    already_spent_usd: Any = 0.0,
) -> dict[str, Any]:
    """Fail-closed preflight for authorized Modal extraction."""
    geometry = assert_geometry_pins()
    expenditure = estimate_pilot_expenditure()
    # Prefer the verified resource envelope when projecting spend.
    if projected_usd is None:
        projected_usd = expenditure["paired_sessions_envelope_usd"]
    budget = require_zero_budget_or_authorized(projected_usd=projected_usd)
    cumulative = assert_cumulative_budget(
        projected_usd=projected_usd,
        already_spent_usd=already_spent_usd,
        ceiling_usd=PILOT_PLANNING_CEILING_USD,
    )
    identity = runtime_identity or expected_runtime_identity()
    pins = verify_runtime_identity(identity)
    plans = build_session_launch_plans()
    kwargs = build_modal_function_kwargs()
    if kwargs["retries"] != 0:
        raise PreflightError("automatic retries are forbidden")
    if kwargs.get("gpu") != EXTRACTION_PINS["gpu"]:
        raise PreflightError("Modal GPU must match EXTRACTION_PINS")
    if not git_commit_sha:
        raise PreflightError("clean committed execution SHA required")
    if working_tree == "dirty":
        raise PreflightError("execution requires a clean committed working tree")
    return {
        "ok": True,
        "task": TASK_ID,
        "budget": budget,
        "cumulative": cumulative,
        "expenditure_estimate": expenditure,
        "pins": pins,
        "geometry": geometry,
        "modal_kwargs": kwargs,
        "aggregate_watchdog_seconds": AGGREGATE_WATCHDOG_SECONDS,
        "session_launch_plans": {
            sid: {
                "session_id": p.session_id,
                "process_isolation": p.process_isolation,
                "model_initialization": p.model_initialization,
                "run_id": (
                    RUN_ID_SESSION_A if sid == PROPOSED_SESSION_A else RUN_ID_SESSION_B
                ),
            }
            for sid, p in plans.items()
        },
        "paid_execution_permitted": paid_execution_permitted(),
        "git_commit_sha": git_commit_sha,
        "working_tree": working_tree,
        "n_recurrences": N_ITERATIONS,
        "model_dim": REQUIRED_MODEL_DIM,
        "pilot_n_records": PILOT_N_RECORDS,
    }


def path_c_extract_one_adapter(
    *,
    model: Any,
    tokenizer: Any,
    pool: str = "primary",
    tokenizer_id: str = "pinned_huginn",
    lexicon: dict[str, tuple[float, float, float]] | None = None,
    load_meta: dict[str, Any] | None = None,
) -> ExtractFn:
    """Wire validated Path-C ``extract_one``; stack genuine capture iterations."""
    from routerinterp.datasets.qc import QCEngine
    from routerinterp.representations.extract import extract_one

    engine = QCEngine()

    def extract(record: dict[str, Any], session_id: str) -> np.ndarray:
        del session_id
        artifact = extract_one(
            model,
            record,
            tokenizer,
            pool=pool,
            tokenizer_id=tokenizer_id,
            lexicon=lexicon,
            engine=engine,
            allow_cpu_fixture=False,
            load_meta=load_meta,
        )
        expected = record.get("pilot_text_sha256") or record.get("text_sha256")
        if expected:
            verify_artifact_text_hash(artifact, expected_text_sha256=str(expected))
        return activations_from_extract_artifact(artifact)

    extract.is_mock = False  # type: ignore[attr-defined]
    return extract


def make_realistic_mock_extract(
    *,
    seed: int = 20261217,
    dim: int = REQUIRED_MODEL_DIM,
) -> ExtractFn:
    """Mock that returns genuine-shaped ``(8, 1536)`` arrays (no duplication)."""
    if dim != REQUIRED_MODEL_DIM:
        raise ActivationSchemaError(
            f"production mock requires dim={REQUIRED_MODEL_DIM}, got {dim}"
        )
    rng = np.random.Generator(np.random.PCG64(seed))
    cache: dict[str, np.ndarray] = {}

    def mock_extract(record: dict[str, Any], session_id: str) -> np.ndarray:
        rid = str(record["record_id"])
        if rid not in cache:
            # Eight independent recurrence vectors — never duplicated EOC.
            cache[rid] = rng.normal(size=(N_ITERATIONS, dim)).astype(np.float64)
        salt = 1 if session_id == PROPOSED_SESSION_A else 2
        digest = __import__("hashlib").sha256(rid.encode()).hexdigest()
        local = np.random.Generator(
            np.random.PCG64(seed + salt + int(digest[:8], 16) % 10_000)
        )
        noise = local.normal(scale=0.01, size=(N_ITERATIONS, dim))
        return assert_activation_tensor(cache[rid] + noise, record_id=rid)

    mock_extract.is_mock = True  # type: ignore[attr-defined]
    return mock_extract


def _normalize_extract_output(
    raw: dict[str, Any] | np.ndarray,
    *,
    record_id: str,
) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        return assert_activation_tensor(raw, record_id=record_id)
    if isinstance(raw, dict):
        return assert_activation_tensor(
            activations_from_extract_artifact(raw), record_id=record_id
        )
    raise ActivationSchemaError(f"unsupported extract output type: {type(raw)}")


def _run_id_for_session(session_id: str) -> str:
    if session_id == PROPOSED_SESSION_A:
        return RUN_ID_SESSION_A
    if session_id == PROPOSED_SESSION_B:
        return RUN_ID_SESSION_B
    raise PreflightError(f"unknown session_id {session_id!r}")


def run_session_extraction(
    *,
    session_id: str,
    records: list[dict[str, Any]],
    runtime_identity: dict[str, Any],
    extract_fn: ExtractFn,
    lifecycle_meta: dict[str, Any],
    output_dir: Path | None = None,
    cancel_token: CancelToken | None = None,
    paid_execution_authorized: bool = False,
    resume: bool = False,
    execution_sha: str = "unbound-local",
    run_id: str | None = None,
    volume_persistence: IncrementalVolumePersistence | None = None,
    observed_runtime: dict[str, Any] | None = None,
    launch_id: str | None = None,
    function_call_id: str | None = None,
    allow_resume_same_init: bool = False,
) -> dict[str, Any]:
    """Extract one session with pin verification, checkpointing, and cancel.

    Default ``resume=False`` (IER-01-F7): paired reproducibility uses
    launch-unique directories; cross-initialization resume is refused.
    """
    if session_id not in {PROPOSED_SESSION_A, PROPOSED_SESSION_B}:
        raise PreflightError(f"unknown session_id {session_id!r}")
    is_mock = bool(getattr(extract_fn, "is_mock", False))
    extractor_kind = EXTRACTOR_KIND_MOCK if is_mock else EXTRACTOR_KIND_PATH_C_REMOTE
    if not paid_execution_authorized and not is_mock:
        raise PreflightError(
            "T011-R2 session extraction is fail-closed without paid authorization"
        )
    verify_runtime_identity(runtime_identity)
    if observed_runtime is not None:
        verify_observed_runtime_properties(observed_runtime)
    if lifecycle_meta.get("process_isolation") != "separate_os_process_required":
        raise PreflightError("session requires separate OS process isolation")
    if lifecycle_meta.get("model_initialization") != "cold_load_from_pinned_checkpoint":
        raise PreflightError("session requires cold model initialization")
    if len(records) != PILOT_N_RECORDS:
        raise PreflightError(
            f"pilot must retain {PILOT_N_RECORDS} records; got {len(records)}"
        )

    identity = _collector_lifecycle_identity(lifecycle_meta)
    model_init_id = str(identity["model_init_id"])
    if is_mock:
        base = run_id or _run_id_for_session(session_id)
        session_run_id = str(base) if str(base).startswith("MOCK-") else f"MOCK-{base}"
    else:
        session_run_id = run_id or _run_id_for_session(session_id)
    text_hashes = {
        str(r["record_id"]): str(
            r.get("pilot_text_sha256") or r.get("text_sha256") or ""
        )
        for r in records
    }
    record_ids = [str(r["record_id"]) for r in records]
    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    completed: dict[str, np.ndarray] = {}
    activation_hashes: dict[str, str] = {}
    record_init_ids: dict[str, str] = {}
    pending_ids = list(record_ids)
    persistence = volume_persistence or IncrementalVolumePersistence()
    if out_dir is not None:
        ckpt = load_session_checkpoint(out_dir)
        if ckpt:
            binding = ckpt.get("binding") or {}
            prior_sha = binding.get("execution_sha")
            prior_init = binding.get("model_init_id")
            prior_launch = binding.get("launch_id")
            if prior_sha and prior_sha != execution_sha:
                raise PreflightError(
                    "checkpoint execution_sha mismatch; refuse resume "
                    "(clear launch-unique volume path before relaunch)"
                )
            if binding.get("run_id") and binding["run_id"] != session_run_id:
                raise PreflightError("checkpoint run_id mismatch; refuse resume")
            if prior_launch and launch_id and prior_launch != launch_id:
                raise PreflightError(
                    "checkpoint launch_id mismatch; refuse cross-launch resume"
                )
            if prior_init and prior_init != model_init_id:
                raise PreflightError(
                    "checkpoint model_init_id mismatch; refuse "
                    "cross-initialization resume (IER-01-F7)"
                )
            if not resume and not allow_resume_same_init:
                if ckpt.get("completed_ids"):
                    raise PreflightError(
                        "existing session artifacts found but resume disabled; "
                        "use a launch-unique output directory"
                    )
            elif resume or allow_resume_same_init:
                for rid in list(ckpt.get("completed_ids") or []):
                    path = out_dir / f"{rid}.npy"
                    if path.is_file():
                        arr = assert_activation_tensor(np.load(path), record_id=rid)
                        completed[rid] = arr
                        activation_hashes[rid] = activation_sha256(arr)
                        record_init_ids[rid] = str(
                            (binding.get("record_init_ids") or {}).get(
                                rid, prior_init or model_init_id
                            )
                        )
                        if rid in pending_ids:
                            pending_ids.remove(rid)

    def _persist_checkpoint(status: str) -> None:
        if out_dir is None:
            return
        binding = bind_checkpoint_identity(
            run_id=session_run_id,
            session_id=session_id,
            execution_sha=execution_sha,
            record_ids=record_ids,
            text_hashes=text_hashes,
            activation_hashes=activation_hashes,
            completed_ids=sorted(completed),
            pending_ids=pending_ids,
            extractor_kind=extractor_kind,
            model_init_id=model_init_id,
            container_id=str(identity["container_id"]),
            hostname=str(identity["hostname"]),
            pid=int(identity["pid"]),
            boot_time_unix=float(identity["boot_time_unix"]),
            cuda_device_uuid=identity.get("cuda_device_uuid"),
            function_call_id=function_call_id,
            launch_id=launch_id,
            observed_runtime=observed_runtime,
            record_init_ids=record_init_ids,
        )
        write_session_checkpoint(
            out_dir,
            session_id=session_id,
            completed_ids=sorted(completed),
            pending_ids=pending_ids,
            status=status,
            binding=binding,
            extra={
                "pid": int(identity["pid"]),
                "run_id": session_run_id,
                "extractor_kind": extractor_kind,
                "container_id": identity["container_id"],
                "model_init_id": model_init_id,
                "launch_id": launch_id,
            },
        )

    token = cancel_token or CancelToken()
    status = "running"
    try:
        for record in records:
            rid = str(record["record_id"])
            if rid in completed:
                continue
            if token.cancelled:
                status = "cancelled"
                raise PreflightError(token.reason or "cancel_requested")
            raw = extract_fn(record, session_id)
            arr = _normalize_extract_output(raw, record_id=rid)
            completed[rid] = arr
            activation_hashes[rid] = activation_sha256(arr)
            record_init_ids[rid] = model_init_id
            if out_dir is not None:
                np.save(out_dir / f"{rid}.npy", arr)
                artifact = {
                    "record_id": rid,
                    "session_id": session_id,
                    "run_id": session_run_id,
                    "execution_sha": execution_sha,
                    "extractor_kind": extractor_kind,
                    "model_init_id": model_init_id,
                    "container_id": identity["container_id"],
                    "text_sha256": text_hashes.get(rid),
                    "activation_sha256": activation_hashes[rid],
                    "shape": list(arr.shape),
                    "n_iterations": N_ITERATIONS,
                    "model_dim": REQUIRED_MODEL_DIM,
                }
                (out_dir / f"{rid}.json").write_text(
                    json.dumps(artifact, indent=2, sort_keys=True) + "\n"
                )
                pending_ids = [x for x in pending_ids if x != rid]
                _persist_checkpoint("running")
                persistence.note_write(record_id=rid)
        status = "completed"
    except Exception:
        if out_dir is not None:
            _persist_checkpoint("interrupted" if not token.cancelled else "cancelled")
            persistence.commit(stage="interrupt")
        raise
    if out_dir is not None:
        _persist_checkpoint(status)
        persistence.commit(stage="complete")
    # Refuse mixed init IDs within a completed session.
    if len(set(record_init_ids.values())) > 1:
        raise PreflightError(
            "session mixes multiple model_init_id values; refuse (IER-01-F7)"
        )
    return {
        "session_id": session_id,
        "run_id": session_run_id,
        "n_records": len(completed),
        "n_iterations": N_ITERATIONS,
        "model_dim": REQUIRED_MODEL_DIM,
        "lifecycle": {
            **lifecycle_meta,
            **identity,
            "extractor_kind": extractor_kind,
        },
        "runtime_identity": runtime_identity,
        "observed_runtime_verified": observed_runtime is not None,
        "activations": completed,
        "activation_hashes": activation_hashes,
        "output_dir": str(out_dir) if out_dir else None,
        "status": status,
        "execution_sha": execution_sha,
        "extractor_kind": extractor_kind,
        "launch_id": launch_id,
        "volume_persistence": {
            "n_writes": persistence.n_writes,
            "n_commits": persistence.n_commits,
        },
    }


def _session_worker(payload: dict[str, Any], queue: Any) -> None:
    """Cold-start worker process for one session (independent OS process)."""
    try:
        extract_factory = payload["extract_factory"]
        extract_fn = extract_factory()
        out_dir = Path(payload["output_dir"]) if payload.get("output_dir") else None
        if out_dir is None:
            raise PreflightError(
                "independent process extraction requires output_dir for "
                "activation persistence"
            )
        result = run_session_extraction(
            session_id=payload["session_id"],
            records=payload["records"],
            runtime_identity=payload["runtime_identity"],
            extract_fn=extract_fn,
            lifecycle_meta={
                "process_isolation": "separate_os_process_required",
                "model_initialization": "cold_load_from_pinned_checkpoint",
                "model_init_id": f"init-{payload['session_id']}-{os.getpid()}",
                "pid": os.getpid(),
            },
            output_dir=out_dir,
            paid_execution_authorized=payload.get("paid_execution_authorized", False),
            resume=bool(payload.get("resume", False)),
            execution_sha=str(payload.get("execution_sha") or "unbound-local"),
            run_id=payload.get("run_id"),
            observed_runtime=payload.get("observed_runtime"),
            launch_id=payload.get("launch_id"),
            function_call_id=payload.get("function_call_id"),
        )
        # Persist tensors on disk; return compact metadata only.
        queue.put(
            {
                "ok": True,
                "result": {
                    "session_id": result["session_id"],
                    "n_records": result["n_records"],
                    "n_iterations": result["n_iterations"],
                    "model_dim": result["model_dim"],
                    "lifecycle": result["lifecycle"],
                    "runtime_identity": result["runtime_identity"],
                    "output_dir": result["output_dir"],
                    "status": result["status"],
                    "completed_ids": sorted(result["activations"]),
                },
            }
        )
    except Exception as exc:  # noqa: BLE001 — marshal to parent
        queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _load_session_activations_from_dir(
    output_dir: Path, record_ids: list[str]
) -> dict[str, np.ndarray]:
    activations: dict[str, np.ndarray] = {}
    for rid in record_ids:
        path = output_dir / f"{rid}.npy"
        if not path.is_file():
            raise PreflightError(f"missing persisted activation: {path}")
        activations[rid] = assert_activation_tensor(np.load(path), record_id=rid)
    return activations


def run_session_in_independent_process(
    *,
    session_id: str,
    records: list[dict[str, Any]],
    runtime_identity: dict[str, Any],
    extract_factory: Callable[[], ExtractFn],
    output_dir: Path,
    paid_execution_authorized: bool = False,
    execution_sha: str = "unbound-local",
    run_id: str | None = None,
    observed_runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Launch one session in a fresh OS process with cold model initialization."""
    ctx = mp.get_context("spawn")
    queue: Any = ctx.Queue()
    payload = {
        "session_id": session_id,
        "records": records,
        "runtime_identity": runtime_identity,
        "extract_factory": extract_factory,
        "output_dir": str(output_dir),
        "paid_execution_authorized": paid_execution_authorized,
        "resume": False,
        "execution_sha": execution_sha,
        "run_id": run_id or _run_id_for_session(session_id),
        "observed_runtime": observed_runtime,
        "launch_id": None,
    }
    proc = ctx.Process(target=_session_worker, args=(payload, queue))
    proc.start()
    proc.join()
    if queue.empty():
        raise PreflightError(
            f"session {session_id} process exited without result "
            f"(exitcode={proc.exitcode})"
        )
    message = queue.get()
    if not message.get("ok"):
        raise PreflightError(str(message.get("error")))
    result = message["result"]
    result["lifecycle"]["pid"] = proc.pid
    result["activations"] = _load_session_activations_from_dir(
        Path(result["output_dir"]),
        [str(r["record_id"]) for r in records],
    )
    return result


def run_paired_sessions(
    *,
    records: list[dict[str, Any]],
    extract_factory: Callable[[], ExtractFn] | None = None,
    extract_fn: ExtractFn | None = None,
    observed_lifecycles: dict[str, dict[str, Any]] | None = None,
    runtime_identity: dict[str, Any] | None = None,
    paid_execution_authorized: bool = False,
    output_root: Path | None = None,
    require_independent_processes: bool = True,
    execution_sha: str = "unbound-local",
    observed_runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run sessions A and B with independent lifecycle validation.

    Production default: each session runs in a separate OS process. Tests may
    set ``require_independent_processes=False`` only when injecting an explicit
    same-process extract_fn (still requires distinct lifecycle metadata).
    """
    if len(records) != PILOT_N_RECORDS:
        raise PreflightError(
            f"pilot must retain {PILOT_N_RECORDS} records; got {len(records)}"
        )
    identity = runtime_identity or expected_runtime_identity()
    verify_runtime_identity(identity)
    plans = build_session_launch_plans()
    session_outputs: dict[str, Any] = {}

    if require_independent_processes:
        if extract_factory is None:
            if extract_fn is not None and getattr(extract_fn, "is_mock", False):

                def extract_factory() -> ExtractFn:
                    return extract_fn  # type: ignore[return-value]

            else:
                raise PreflightError(
                    "independent process execution requires extract_factory"
                )
        pids = []
        inits = []
        if output_root is None:
            raise PreflightError(
                "independent process mode requires output_root for checkpoints"
            )
        for session_id in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
            out_dir = Path(output_root) / session_id
            result = run_session_in_independent_process(
                session_id=session_id,
                records=records,
                runtime_identity=identity,
                extract_factory=extract_factory,
                output_dir=out_dir,
                paid_execution_authorized=paid_execution_authorized,
                execution_sha=execution_sha,
                run_id=_run_id_for_session(session_id),
                observed_runtime=observed_runtime,
            )
            session_outputs[session_id] = result
            pids.append(result["lifecycle"]["pid"])
            inits.append(result["lifecycle"]["model_init_id"])
        if len(set(pids)) != 2:
            raise PreflightError("sessions did not run in distinct OS processes")
        if len(set(inits)) != 2:
            raise PreflightError("sessions did not use distinct model init IDs")
        lifecycle_ok = {
            "ok": True,
            "distinct_pids": True,
            "distinct_model_init_ids": True,
            "pids": {
                PROPOSED_SESSION_A: session_outputs[PROPOSED_SESSION_A]["lifecycle"][
                    "pid"
                ],
                PROPOSED_SESSION_B: session_outputs[PROPOSED_SESSION_B]["lifecycle"][
                    "pid"
                ],
            },
        }
    else:
        if extract_fn is None:
            raise PreflightError("same-process mode requires extract_fn")
        if observed_lifecycles is None:
            raise PreflightError("same-process mode requires observed_lifecycles")
        lifecycle_ok = assert_independent_lifecycles(observed_lifecycles)
        for session_id in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
            meta = {
                "process_isolation": plans[session_id].process_isolation,
                "model_initialization": plans[session_id].model_initialization,
                **observed_lifecycles[session_id],
            }
            out_dir = (
                Path(output_root) / session_id if output_root is not None else None
            )
            session_outputs[session_id] = run_session_extraction(
                session_id=session_id,
                records=records,
                runtime_identity=identity,
                extract_fn=extract_fn,
                lifecycle_meta=meta,
                output_dir=out_dir,
                paid_execution_authorized=paid_execution_authorized,
                execution_sha=execution_sha,
                run_id=_run_id_for_session(session_id),
                observed_runtime=observed_runtime,
            )
    return {
        "ok": True,
        "lifecycle_validation": lifecycle_ok,
        "sessions": session_outputs,
        "runtime_identity": identity,
        "pins": EXTRACTION_PINS,
        "independent_processes": require_independent_processes,
    }


def session_orchestrator_body(
    payload: dict[str, Any],
    *,
    extract_fn: ExtractFn | None = None,
) -> dict[str, Any]:
    """Remote/local body for one session extraction (Modal GPU function target)."""
    session_id = str(payload.get("session_id") or "")
    git_commit_sha = str(payload.get("git_commit_sha") or "")
    if not git_commit_sha:
        raise PreflightError("execution Git SHA required")
    paid = bool(payload.get("paid_execution_authorized"))
    if not paid and extract_fn is None:
        raise PreflightError("unpaid orchestrator requires injected extract_fn")
    if paid:
        verify_worker_authorization(payload)
    identity = payload.get("runtime_identity") or expected_runtime_identity()
    verify_runtime_identity(identity)
    observed = payload.get("observed_runtime")
    if observed is not None:
        verify_observed_runtime_properties(observed)
    records = payload.get("records")
    if not records:
        raise PreflightError("orchestrator payload missing records")
    output_dir = Path(str(payload.get("output_dir") or f"/tmp/{session_id}"))
    volume = IncrementalVolumePersistence(
        commit_fn=payload.get("volume_commit_fn"),
        every_n=int(payload.get("volume_commit_every_n") or 1),
    )
    if extract_fn is None:
        raise PreflightError(
            "production Path-C extract_fn must be constructed on the GPU worker "
            "via load_pretrained_shared_model + path_c_extract_one_adapter"
        )
    result = run_session_extraction(
        session_id=session_id,
        records=list(records),
        runtime_identity=identity,
        extract_fn=extract_fn,
        lifecycle_meta={
            "process_isolation": "separate_os_process_required",
            "model_initialization": "cold_load_from_pinned_checkpoint",
            "model_init_id": f"init-{session_id}-{os.getpid()}",
            "pid": os.getpid(),
            "container_id": payload.get("container_id"),
            "cuda_device_uuid": payload.get("cuda_device_uuid"),
        },
        output_dir=output_dir,
        paid_execution_authorized=paid or bool(getattr(extract_fn, "is_mock", False)),
        resume=False,
        execution_sha=git_commit_sha,
        run_id=str(payload.get("run_id") or _run_id_for_session(session_id)),
        volume_persistence=volume,
        observed_runtime=observed,
        cancel_token=payload.get("cancel_token"),
        launch_id=payload.get("launch_id"),
        function_call_id=payload.get("function_call_id"),
    )
    result["git_commit_sha"] = git_commit_sha
    result["task"] = TASK_ID
    result["function_qualname"] = "t011_r2_session_orchestrator"
    result["authorization"] = {"verified": bool(paid)}
    return result


def launch_modal_extraction(
    *,
    root: Path,
    projected_usd: Any | None = None,
    already_spent_usd: Any = 0.0,
) -> dict[str, Any]:
    """Authorized launcher seam for paired Modal session extraction.

    Constructs the real launch plan and refuses when spend is unauthorized.
    When authorized after independent audit, this is the entrypoint that
    creates the detached app and spawns independent session functions.
    """
    expenditure = estimate_pilot_expenditure()
    projected = (
        expenditure["paired_sessions_envelope_usd"]
        if projected_usd is None
        else projected_usd
    )
    rows = load_pilot_extraction_rows(root)
    require_zero_budget_or_authorized(projected_usd=projected)
    if not paid_execution_permitted():
        raise PreflightError(
            "T011-R2 Modal extraction launch is not authorized under the $0 "
            f"execution-integration budget (set GPU_EXECUTION_AUTHORIZED and "
            f"{PAID_EXECUTE_ENV}=1 only after independent audit). "
            f"Prepared {len(rows)} pilot rows; envelope "
            f"${float(projected):.4f}; ceiling "
            f"${PILOT_PLANNING_CEILING_USD:.2f}."
        )
    # Defense in depth: re-assert both cumulative ceilings from unique billing.
    from routerinterp.representations.t011_r2.expenditure import (
        assert_dual_budget_gates,
        load_archived_billing_unique,
    )

    dual = assert_dual_budget_gates(
        projected_usd=float(projected),
        billing_unique=load_archived_billing_unique(),
    )
    spent = float(dual["t011_r2"]["already_spent_usd"])
    if already_spent_usd is not None:
        spent = max(spent, float(already_spent_usd))
    sha, tree = require_verified_git_sha(allow_dirty=False)
    preflight = preflight_modal_extraction(
        projected_usd=projected,
        runtime_identity=expected_runtime_identity(),
        git_commit_sha=sha,
        working_tree=tree,
        already_spent_usd=spent,
    )
    preflight["dual_budget"] = dual
    auth_by_session = {
        PROPOSED_SESSION_A: build_auth_payload(
            git_commit_sha=sha,
            run_id=RUN_ID_SESSION_A,
            paid_execution_authorized=True,
        ),
        PROPOSED_SESSION_B: build_auth_payload(
            git_commit_sha=sha,
            run_id=RUN_ID_SESSION_B,
            paid_execution_authorized=True,
        ),
    }
    from modal_jobs import t011_r2_runtime as runtime

    return runtime.launch_paired_sessions(
        records=rows,
        git_commit_sha=sha,
        preflight=preflight,
        auth_by_session=auth_by_session,
        already_spent_usd=spent,
    )


# Backward-compatible alias used by earlier readiness tests.
def make_mock_extract(
    *, dim: int = REQUIRED_MODEL_DIM, seed: int = 20261217
) -> ExtractFn:
    return make_realistic_mock_extract(seed=seed, dim=dim)


def picklable_mock_extract_factory() -> ExtractFn:
    """Module-level factory for spawn-based independent process tests."""
    return make_realistic_mock_extract(seed=20261217, dim=REQUIRED_MODEL_DIM)
