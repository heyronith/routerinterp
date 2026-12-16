"""End-of-core carried-state capture before input reinjection."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from routerinterp.architecture.mapping import END_OF_CORE_PHYSICAL_LAYER
from routerinterp.fidelity.numerical_policy import (
    SCIENTIFIC_BATCH_SIZE,
    assert_scientific_batch_geometry,
)
from routerinterp.instrumentation.conditions import run_causal_condition
from routerinterp.instrumentation.geometry import is_cpu_fixture_model
from routerinterp.instrumentation.hooks import InstrumentationRecord
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.runtime import (
    assert_inference_mode,
    assert_tokens_on_model_device,
    place_tokens,
    verify_pretrained_checkpoint,
)
from routerinterp.representations.spec import CAPTURE_SITE, LAST_TOKEN_POLICY
from routerinterp.runtime.huginn import HuginnMinimal


def end_of_core_physical_layer(model: HuginnMinimal) -> int:
    if is_cpu_fixture_model(model):
        return int(model.cfg.loop_end_layer - 1)
    if int(model.cfg.loop_end_layer - 1) != END_OF_CORE_PHYSICAL_LAYER:
        raise ExtractionError(
            "pretrained extraction requires physical end-of-core layer 19"
        )
    return END_OF_CORE_PHYSICAL_LAYER


def assert_finite_tensor(tensor: Tensor, *, context: str) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise ExtractionError(f"non-finite activation values in {context}")


def assert_finite_values(values: list[float], *, context: str) -> None:
    for value in values:
        if value != value or value in {float("inf"), float("-inf")}:
            raise ExtractionError(f"non-finite activation values in {context}")


def _tensor_sha256(tensor: Tensor) -> str:
    import hashlib

    payload = tensor.detach().to(dtype=torch.float32).contiguous().cpu().numpy()
    return hashlib.sha256(payload.tobytes()).hexdigest()


def last_token_vector(state: Tensor, *, last_token_index: int) -> Tensor:
    if state.ndim != 3:
        raise ExtractionError(f"carried state must be B×L×D, got {tuple(state.shape)}")
    batch, seq_len, _dim = state.shape
    if batch != SCIENTIFIC_BATCH_SIZE:
        raise ExtractionError(f"batch size {batch} != locked B=1")
    if last_token_index < 0 or last_token_index >= seq_len:
        raise ExtractionError(
            f"last_token_index {last_token_index} out of range for seq_len={seq_len}"
        )
    return state[0, last_token_index].detach().clone()


def assert_capture_geometry(
    record: InstrumentationRecord,
    *,
    n_tokens: int,
    last_token_index: int,
    model: HuginnMinimal,
) -> dict[str, Any]:
    loop_times = int(model.cfg.loop_times)
    if set(record.end_of_core_states) != set(range(loop_times)):
        raise ExtractionError(
            "end-of-core iterations are not 0..loop_times-1: "
            f"{sorted(record.end_of_core_states)}"
        )
    for it, state in record.end_of_core_states.items():
        if tuple(state.shape) != (1, n_tokens, int(model.cfg.model_dim)):
            raise ExtractionError(
                f"iteration {it} geometry {tuple(state.shape)} != "
                f"(1, {n_tokens}, {model.cfg.model_dim})"
            )
    if len(record.injection_records) != loop_times:
        raise ExtractionError(
            f"expected {loop_times} injection records, "
            f"got {len(record.injection_records)}"
        )
    for it in range(loop_times - 1):
        carried = record.end_of_core_states[it]
        nxt = record.injection_records[it + 1]
        if nxt.iteration != it + 1:
            raise ExtractionError(
                f"injection iteration {nxt.iteration} != {it + 1}"
            )
        if not torch.equal(nxt.before_injection, carried):
            raise ExtractionError(
                f"carried state at iteration {it} is not the pre-reinjection "
                f"state of iteration {it + 1}"
            )
    last = record.end_of_core_states[loop_times - 1]
    for it, state in record.end_of_core_states.items():
        assert_finite_tensor(state, context=f"end_of_core[{it}]")
    if last_token_index != n_tokens - 1:
        raise ExtractionError("last-token index must be n_tokens - 1")
    return {
        "ok": True,
        "loop_times": loop_times,
        "physical_layer": end_of_core_physical_layer(model),
        "batch_size": 1,
        "seq_len": n_tokens,
        "last_token_index": last_token_index,
        "model_dim": int(model.cfg.model_dim),
        "pre_reinjection_aligned": True,
        "capture_site": CAPTURE_SITE,
        "last_token_policy": LAST_TOKEN_POLICY,
        "final_iteration_state_sha256": _tensor_sha256(last),
    }


@torch.inference_mode()
def capture_end_of_core(
    model: HuginnMinimal,
    token_ids: list[int] | tuple[int, ...],
    *,
    last_token_index: int,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run unmodified condition A and capture last-token end-of-core states."""
    if not token_ids:
        raise ExtractionError("token_ids must be non-empty")
    inference = assert_inference_mode()
    if not allow_cpu_fixture:
        verify_pretrained_checkpoint(model, load_meta)
    tokens = place_tokens(token_ids, model=model)
    placement = assert_tokens_on_model_device(tokens, model)
    assert_scientific_batch_geometry(tokens, context="t010_extraction")
    n_tokens = int(tokens.shape[1])
    if last_token_index != n_tokens - 1:
        raise ExtractionError(
            "extraction last-token index must equal the untruncated sequence end"
        )
    if n_tokens > int(model.cfg.max_positions):
        raise ExtractionError("sequence exceeds model max_positions")
    record = run_causal_condition(
        model,
        tokens,
        condition="A",
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    geometry = assert_capture_geometry(
        record,
        n_tokens=n_tokens,
        last_token_index=last_token_index,
        model=model,
    )
    physical = end_of_core_physical_layer(model)
    iterations: list[dict[str, Any]] = []
    for it in range(int(model.cfg.loop_times)):
        state = record.end_of_core_states[it]
        vector = last_token_vector(state, last_token_index=last_token_index)
        assert_finite_tensor(vector, context=f"last_token[{it}]")
        values = [float(v) for v in vector.float().tolist()]
        assert_finite_values(values, context=f"last_token_values[{it}]")
        iterations.append(
            {
                "recurrent_iteration": it,
                "physical_layer": physical,
                "token_index": last_token_index,
                "token_position": "last",
                "seq_len": n_tokens,
                "n_tokens": n_tokens,
                "model_dim": int(vector.numel()),
                "dtype": str(vector.dtype).replace("torch.", ""),
                "last_token_values": values,
                "last_token_sha256": _tensor_sha256(vector),
                "full_state_sha256": _tensor_sha256(state),
            }
        )
    runtime = record.extras.get("runtime_policy", {})
    return {
        "condition": "A",
        "geometry": geometry,
        "runtime_policy": runtime,
        "iterations": iterations,
        "n_iterations": len(iterations),
        "full_activation_dump": False,
        "inference_mode": inference,
        "token_placement": placement,
        "finite_activations": True,
    }
