"""Path-C co-extraction: end-of-core activations + 24 routing sites."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from routerinterp.datasets.qc import QCEngine
from routerinterp.fidelity.numerical_policy import assert_scientific_batch_geometry
from routerinterp.instrumentation.conditions import run_causal_condition
from routerinterp.representations.capture import (
    assert_capture_geometry,
    end_of_core_physical_layer,
    last_token_vector,
)
from routerinterp.representations.catalog import assert_discovery_row, narrative_text
from routerinterp.representations.covariates import narrative_covariates
from routerinterp.representations.errors import ExtractionError
from routerinterp.representations.identity import sha256_text
from routerinterp.representations.runtime import (
    assert_inference_mode,
    assert_special_token_policy,
    assert_tokens_on_model_device,
    place_tokens,
    verify_pretrained_checkpoint,
)
from routerinterp.representations.t011_r2.activations import (
    activations_from_extract_artifact,
)
from routerinterp.representations.t011_r2.pilot_catalog import verify_artifact_text_hash
from routerinterp.representations.t011_r2.safeguards import activation_sha256
from routerinterp.representations.t012.routing_capture import (
    extract_primary_window_sites,
    verify_checkpoint_routing_semantics,
)
from routerinterp.representations.t012.spec import (
    LOOP_TIMES,
    MODEL_DIM,
    N_EXPERTS_HUGINN,
    N_ROUTING_SITES,
    TOP_K,
)
from routerinterp.representations.tokenize import tokenize_narrative
from routerinterp.runtime.huginn import HuginnMinimal


@torch.inference_mode()
def capture_activations_and_routing(
    model: HuginnMinimal,
    token_ids: list[int] | tuple[int, ...],
    *,
    last_token_index: int,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Condition-A forward with end-of-core activations and routing sites."""
    if not token_ids:
        raise ExtractionError("token_ids must be non-empty")
    inference = assert_inference_mode()
    if not allow_cpu_fixture:
        verify_pretrained_checkpoint(model, load_meta)
    tokens = place_tokens(token_ids, model=model)
    placement = assert_tokens_on_model_device(tokens, model)
    assert_scientific_batch_geometry(tokens, context="t012_routing_extraction")
    n_tokens = int(tokens.shape[1])
    if last_token_index != n_tokens - 1:
        raise ExtractionError(
            "extraction last-token index must equal the untruncated sequence end"
        )
    if n_tokens > int(model.cfg.max_positions):
        raise ExtractionError("sequence exceeds model max_positions")

    # Checkpoint routing semantics vs HuginnRuntimeConfig pins
    verify_checkpoint_routing_semantics(
        n_experts_observed=int(model.cfg.num_experts),
        top_k_observed=int(model.cfg.num_activated_experts),
        n_experts_pin=N_EXPERTS_HUGINN,
        top_k_pin=TOP_K,
    )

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
    activation_rows: list[np.ndarray] = []
    for it in range(int(model.cfg.loop_times)):
        state = record.end_of_core_states[it]
        vector = last_token_vector(state, last_token_index=last_token_index)
        if not bool(torch.isfinite(vector).all()):
            raise ExtractionError(f"non-finite activation at iteration {it}")
        values = [float(v) for v in vector.float().tolist()]
        activation_rows.append(np.asarray(values, dtype=np.float64))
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
            }
        )
    activations = np.stack(activation_rows, axis=0)
    if activations.shape != (LOOP_TIMES, MODEL_DIM) and not allow_cpu_fixture:
        raise ExtractionError(
            f"activation shape {activations.shape} != ({LOOP_TIMES}, {MODEL_DIM})"
        )
    routing_bundle = extract_primary_window_sites(
        record.routing,
        n_experts=int(model.cfg.num_experts),
        top_k=int(model.cfg.num_activated_experts),
    )
    if routing_bundle["n_sites"] != N_ROUTING_SITES:
        raise ExtractionError(
            f"expected {N_ROUTING_SITES} routing sites, got {routing_bundle['n_sites']}"
        )
    # Token alignment: every site n_tokens matches capture
    for site_id, site in routing_bundle["sites"].items():
        if int(site["n_tokens"]) != n_tokens:
            raise ExtractionError(
                f"{site_id} n_tokens {site['n_tokens']} != capture {n_tokens}"
            )
    return {
        "condition": "A",
        "geometry": geometry,
        "runtime_policy": record.extras.get("runtime_policy", {}),
        "iterations": iterations,
        "n_iterations": len(iterations),
        "activations": activations,
        "activation_sha256": activation_sha256(activations),
        "routing": routing_bundle,
        "inference_mode": inference,
        "token_placement": placement,
        "finite_activations": True,
        "n_experts": int(model.cfg.num_experts),
        "top_k": int(model.cfg.num_activated_experts),
    }


def extract_one_with_routing(
    model: HuginnMinimal,
    row: dict[str, Any],
    tokenizer: Any,
    *,
    pool: str = "primary",
    tokenizer_id: str = "pinned_huginn",
    lexicon: dict[str, tuple[float, float, float]] | None = None,
    engine: QCEngine | None = None,
    allow_cpu_fixture: bool = False,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Discovery-row co-extraction returning activations + routing payload."""
    assert_discovery_row(row, pool=pool)
    text = narrative_text(row)
    special_policy = "cpu_fixture_char" if allow_cpu_fixture else "bos_no_eos"
    tokenized = tokenize_narrative(
        text,
        tokenizer,
        max_positions=int(model.cfg.max_positions),
        tokenizer_id=tokenizer_id,
        special_token_policy=special_policy,
        add_bos=False if allow_cpu_fixture else True,
        add_eos=False,
    )
    specials = assert_special_token_policy(
        tokenized.token_ids,
        tokenizer=tokenizer,
        pretrained=not allow_cpu_fixture,
    )
    capture = capture_activations_and_routing(
        model,
        tokenized.token_ids,
        last_token_index=tokenized.last_token_index,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    engine = engine or QCEngine()
    covariates = narrative_covariates(text, lexicon=lexicon, engine=engine)
    return {
        "record_id": str(row["record_id"]),
        "pool": pool,
        "partition": "discovery",
        "research_category": row.get("research_category"),
        "topic_or_scenario_family": row.get("topic_or_scenario_family")
        or row.get("topic"),
        "text_sha256": sha256_text(text),
        "token_metadata": tokenized.as_dict(),
        "n_tokens": tokenized.n_tokens,
        "last_token_index": tokenized.last_token_index,
        "truncated": False,
        "special_token_policy": specials,
        "capture": {
            "condition": capture["condition"],
            "geometry": capture["geometry"],
            "runtime_policy": capture["runtime_policy"],
            "iterations": capture["iterations"],
            "n_iterations": capture["n_iterations"],
            "full_activation_dump": False,
            "inference_mode": capture["inference_mode"],
            "token_placement": capture["token_placement"],
            "finite_activations": True,
        },
        "activations": capture["activations"],
        "activation_sha256": capture["activation_sha256"],
        "routing": capture["routing"],
        "n_experts": capture["n_experts"],
        "top_k": capture["top_k"],
        "covariates": covariates,
        "direction_estimated": False,
    }


def path_c_routing_extract_adapter(
    *,
    model: Any,
    tokenizer: Any,
    pool: str = "primary",
    tokenizer_id: str = "pinned_huginn",
    lexicon: dict[str, tuple[float, float, float]] | None = None,
    load_meta: dict[str, Any] | None = None,
):
    """Adapter returning (activations, routing_bundle, meta) per record."""
    engine = QCEngine()

    def extract(record: dict[str, Any], session_id: str) -> dict[str, Any]:
        del session_id
        artifact = extract_one_with_routing(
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
        return {
            "activations": np.asarray(artifact["activations"], dtype=np.float64),
            "activation_sha256": artifact["activation_sha256"],
            "routing": artifact["routing"],
            "n_experts": artifact["n_experts"],
            "top_k": artifact["top_k"],
            "record_id": artifact["record_id"],
            "text_sha256": artifact["text_sha256"],
            "n_tokens": artifact["n_tokens"],
        }

    extract.is_mock = False  # type: ignore[attr-defined]
    return extract


def make_mock_routing_extract(
    *,
    seed: int = 20261219,
    dim: int = MODEL_DIM,
    n_experts: int = N_EXPERTS_HUGINN,
    top_k: int = TOP_K,
    reference_hashes: dict[str, str] | None = None,
):
    """Synthetic co-extract with planted geometry; optional hash override."""
    from routerinterp.representations.t012.alignment import (
        synthesize_aligned_routing_bundle,
    )

    rng = np.random.Generator(np.random.PCG64(seed))
    cache: dict[str, np.ndarray] = {}

    def mock_extract(record: dict[str, Any], session_id: str) -> dict[str, Any]:
        del session_id
        rid = str(record["record_id"])
        if rid not in cache:
            cache[rid] = rng.normal(size=(LOOP_TIMES, dim)).astype(np.float64)
        acts = cache[rid]
        digest = activation_sha256(acts)
        if reference_hashes and rid in reference_hashes:
            # For mock co-verify path we accept reference by tagging meta;
            # genuine runs compare real digests.
            digest_for_check = reference_hashes[rid]
        else:
            digest_for_check = digest
        n_tokens = int(record.get("n_tokens") or 16)
        bundle = synthesize_aligned_routing_bundle(
            n_tokens=n_tokens,
            n_experts=n_experts,
            top_k=top_k,
            seed=int(abs(hash(rid)) % 10_000),
        )
        return {
            "activations": acts,
            "activation_sha256": digest_for_check,
            "routing": {
                "ok": True,
                "n_sites": len(bundle["sites"]),
                "n_experts": n_experts,
                "top_k": top_k,
                "layers": list(bundle["layers"]),
                "loop_times": bundle["loop_times"],
                "sites": bundle["sites"],
            },
            "n_experts": n_experts,
            "top_k": top_k,
            "record_id": rid,
            "text_sha256": record.get("text_sha256")
            or record.get("pilot_text_sha256"),
            "n_tokens": n_tokens,
            "mock_raw_activation_sha256": digest,
        }

    mock_extract.is_mock = True  # type: ignore[attr-defined]
    return mock_extract


def activations_compatible_with_t011(
    artifact: dict[str, Any],
) -> np.ndarray:
    """Stack activations from a legacy extract_one artifact if needed."""
    if "activations" in artifact:
        return np.asarray(artifact["activations"], dtype=np.float64)
    return activations_from_extract_artifact(artifact)
