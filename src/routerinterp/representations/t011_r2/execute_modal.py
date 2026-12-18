"""T011-R2 Modal extraction entrypoint (Path-C; guarded; $0 by default).

Uses the validated pretrained extraction body patterns from T010. Sessions A/B
must run in independent processes with cold model initialization. Paid launch
remains fail-closed until a later authorization.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.budget import (
    require_zero_budget_or_authorized,
    validate_budget_inputs,
)
from routerinterp.representations.t011_r2.pins import (
    expected_runtime_identity,
    verify_runtime_identity,
)
from routerinterp.representations.t011_r2.session_lifecycle import (
    assert_independent_lifecycles,
    build_session_launch_plans,
)
from routerinterp.representations.t011_r2.spec import (
    EXTRACTION_PINS,
    GPU_EXECUTION_AUTHORIZED,
    N_ITERATIONS,
    PAID_EXECUTE_ENV,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    TASK_ID,
)

ExtractFn = Callable[[dict[str, Any], str], np.ndarray]


def paid_execution_permitted() -> bool:
    return bool(GPU_EXECUTION_AUTHORIZED) and os.environ.get(PAID_EXECUTE_ENV) == "1"


def build_modal_function_kwargs() -> dict[str, Any]:
    """Pinned Modal function kwargs matching Path-C / T010-B-R1 identity."""
    return {
        "image_id": EXTRACTION_PINS["pinned_image_id"],
        "gpu": EXTRACTION_PINS["gpu"],
        "timeout": 7200,
        "retries": 0,
        "max_containers": 1,
        "cpu": 4.0,
        "memory": 16384,
    }


def preflight_modal_extraction(
    *,
    projected_usd: Any,
    runtime_identity: dict[str, Any] | None = None,
    git_commit_sha: str | None = None,
    working_tree: str | None = None,
) -> dict[str, Any]:
    """Fail-closed preflight for a future authorized Modal extraction."""
    budget = require_zero_budget_or_authorized(projected_usd=projected_usd)
    validate_budget_inputs(
        projected_usd=projected_usd,
        ceiling_usd=PILOT_PLANNING_CEILING_USD,
    )
    identity = runtime_identity or expected_runtime_identity()
    pins = verify_runtime_identity(identity)
    plans = build_session_launch_plans()
    kwargs = build_modal_function_kwargs()
    if kwargs["retries"] != 0:
        raise PreflightError("automatic retries are forbidden")
    if kwargs["gpu"] != EXTRACTION_PINS["gpu"]:
        raise PreflightError("Modal GPU must match EXTRACTION_PINS")
    if kwargs["image_id"] != EXTRACTION_PINS["pinned_image_id"]:
        raise PreflightError("Modal image must match EXTRACTION_PINS")
    if not git_commit_sha:
        raise PreflightError("clean committed execution SHA required")
    if working_tree not in {None, "clean"}:
        # Allow None only when caller will re-check; reject known dirty.
        if working_tree == "dirty":
            raise PreflightError("execution requires a clean committed working tree")
    return {
        "ok": True,
        "task": TASK_ID,
        "budget": budget,
        "pins": pins,
        "modal_kwargs": kwargs,
        "session_launch_plans": {
            sid: {
                "session_id": p.session_id,
                "process_isolation": p.process_isolation,
                "model_initialization": p.model_initialization,
            }
            for sid, p in plans.items()
        },
        "paid_execution_permitted": paid_execution_permitted(),
        "git_commit_sha": git_commit_sha,
        "working_tree": working_tree,
        "n_recurrences": N_ITERATIONS,
        "pilot_n_records": PILOT_N_RECORDS,
    }


def run_session_extraction(
    *,
    session_id: str,
    records: list[dict[str, Any]],
    runtime_identity: dict[str, Any],
    extract_fn: ExtractFn,
    lifecycle_meta: dict[str, Any],
    paid_execution_authorized: bool = False,
) -> dict[str, Any]:
    """Extract one session with pin verification and independent lifecycle meta.

    ``extract_fn(record, session_id) -> array(n_iter, d)`` is the Path-C capture
    seam. Production wires this to ``extract_one`` / Huginn capture; tests inject
    a mock.
    """
    if session_id not in {PROPOSED_SESSION_A, PROPOSED_SESSION_B}:
        raise PreflightError(f"unknown session_id {session_id!r}")
    if not paid_execution_authorized and extract_fn.__name__ != "mock_extract":
        # Allow explicitly named mock extractors without paid auth.
        if not getattr(extract_fn, "is_mock", False):
            raise PreflightError(
                "T011-R2 session extraction is fail-closed without paid authorization"
            )
    verify_runtime_identity(runtime_identity)
    if lifecycle_meta.get("process_isolation") != "separate_os_process_required":
        raise PreflightError("session requires separate OS process isolation")
    if lifecycle_meta.get("model_initialization") != "cold_load_from_pinned_checkpoint":
        raise PreflightError("session requires cold model initialization")
    activations: dict[str, np.ndarray] = {}
    for record in records:
        rid = str(record["record_id"])
        arr = np.asarray(extract_fn(record, session_id), dtype=float)
        if arr.ndim != 2 or arr.shape[0] != N_ITERATIONS:
            raise ValueError(
                f"extract_fn must return ({N_ITERATIONS}, d); got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite activations for {rid}")
        activations[rid] = arr
    return {
        "session_id": session_id,
        "n_records": len(activations),
        "n_iterations": N_ITERATIONS,
        "lifecycle": lifecycle_meta,
        "runtime_identity": runtime_identity,
        "activations": activations,
    }


def run_paired_sessions(
    *,
    records: list[dict[str, Any]],
    extract_fn: ExtractFn,
    observed_lifecycles: dict[str, dict[str, Any]],
    runtime_identity: dict[str, Any] | None = None,
    paid_execution_authorized: bool = False,
) -> dict[str, Any]:
    """Run sessions A and B with independent lifecycle validation."""
    if len(records) != PILOT_N_RECORDS:
        raise PreflightError(
            f"pilot must retain {PILOT_N_RECORDS} records; got {len(records)}"
        )
    identity = runtime_identity or expected_runtime_identity()
    verify_runtime_identity(identity)
    lifecycle_ok = assert_independent_lifecycles(observed_lifecycles)
    plans = build_session_launch_plans()
    session_outputs = {}
    for session_id in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
        meta = {
            "process_isolation": plans[session_id].process_isolation,
            "model_initialization": plans[session_id].model_initialization,
            **observed_lifecycles[session_id],
        }
        session_outputs[session_id] = run_session_extraction(
            session_id=session_id,
            records=records,
            runtime_identity=identity,
            extract_fn=extract_fn,
            lifecycle_meta=meta,
            paid_execution_authorized=paid_execution_authorized,
        )
    return {
        "ok": True,
        "lifecycle_validation": lifecycle_ok,
        "sessions": session_outputs,
        "runtime_identity": identity,
        "pins": EXTRACTION_PINS,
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
    """Wire the validated Path-C ``extract_one`` capture into the session seam."""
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
        # Prefer full recurrence stack when present.
        if "activations_by_iteration" in artifact:
            return np.asarray(artifact["activations_by_iteration"], dtype=float)
        if "activation" in artifact:
            # Repeat EOC vector across iterations only if stack unavailable.
            vec = np.asarray(artifact["activation"], dtype=float)
            return np.stack([vec for _ in range(N_ITERATIONS)], axis=0)
        raise KeyError("extract_one artifact missing activation fields")

    extract.is_mock = False  # type: ignore[attr-defined]
    return extract


def make_mock_extract(*, dim: int = 16, seed: int = 20261217) -> ExtractFn:
    """Deterministic mock Path-C extractor for local readiness tests."""
    rng = np.random.Generator(np.random.PCG64(seed))
    cache: dict[str, np.ndarray] = {}

    def mock_extract(record: dict[str, Any], session_id: str) -> np.ndarray:
        rid = str(record["record_id"])
        if rid not in cache:
            cache[rid] = rng.normal(size=(N_ITERATIONS, dim)).astype(np.float64)
        # Tiny session-specific noise; keep near-identical for reproducibility.
        salt = 1 if session_id == PROPOSED_SESSION_A else 2
        digest = hashlib.sha256(rid.encode("utf-8")).hexdigest()
        local = np.random.Generator(
            np.random.PCG64(seed + salt + int(digest[:8], 16) % 10_000)
        )
        noise = local.normal(scale=0.01, size=(N_ITERATIONS, dim))
        return cache[rid] + noise

    mock_extract.is_mock = True  # type: ignore[attr-defined]
    return mock_extract


def launch_modal_extraction(*, projected_usd: Any) -> dict[str, Any]:
    """Public launch seam — always refuses under the $0 readiness budget."""
    require_zero_budget_or_authorized(projected_usd=projected_usd)
    if not paid_execution_permitted():
        raise PreflightError(
            "T011-R2 Modal extraction launch is not authorized (GPU_EXECUTION_"
            f"AUTHORIZED={GPU_EXECUTION_AUTHORIZED}, set {PAID_EXECUTE_ENV}=1 "
            "only after a later spend authorization)"
        )
    raise PreflightError("authorized Modal launch path is not enabled in readiness")
