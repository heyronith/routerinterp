"""Minimal Huginn forward — source-faithful schedule and state init."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

from routerinterp.models.schedule import build_huginn_execution_schedule
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.injection import DiagonalInputInjection
from routerinterp.runtime.layers import TransformerMoEBlock
from routerinterp.runtime.moe import RoutingTrace
from routerinterp.runtime.norms import GroupRMSNorm
from routerinterp.runtime.rope import RotaryEmbedding

RoutingIndex = tuple[str, int, int]  # (stage, iteration, physical_layer_id)
StageName = Literal["prelude", "recurrent", "coda"]


@dataclass(frozen=True)
class RoutingKey:
    """Index for one logical MoE execution (never overwritten across loops)."""

    stage: StageName
    iteration: int
    layer_id: int

    def as_tuple(self) -> RoutingIndex:
        return (self.stage, self.iteration, self.layer_id)


@dataclass
class InjectionBoundary:
    """Recurrent-state snapshot around diagonal input injection."""

    iteration: int
    before_injection: Tensor
    after_injection: Tensor


@dataclass
class PrefixCache:
    """Activations after a shared prefix boundary for continuation.

    H1 three-layer: store state at a recurrence boundary *before* the next
    injection, then run injection + measurement layers.
    H2 full-tail: store state after completed full recurrences, then finish
    remaining loop iterations + coda. Sequence length is always preserved.
    """

    hidden: Tensor  # pre-injection recurrent state
    input_embeds: Tensor
    freqs_cis: Tensor
    completed_recurrences: int
    seq_len: int
    kind: str  # "h1_three_layer" | "h2_full_tail"


def hashed_normal_state(
    input_embeds: Tensor,
    *,
    model_dim: int,
    cache_len: int = 0,
    identical_batch_init: bool = False,
) -> Tensor:
    """Deterministic eval init — xLLM Huginn._hashed_normal_state.

    Default: batch_term = batch_index * 0.037719 (B=1 ⇒ 0).
    Intervention batching may set ``identical_batch_init=True`` so every row
    uses batch_term 0 (identical initial states; validated vs B=1 references).
    """
    batch_size, seq_len, hidden_dim = input_embeds.shape
    if hidden_dim != model_dim:
        raise ValueError("hidden_dim must equal model_dim at TP=1")
    device = input_embeds.device
    if identical_batch_init:
        batch_term = torch.zeros(batch_size, 1, 1, device=device, dtype=torch.float32)
    else:
        batch = torch.arange(batch_size, device=device, dtype=torch.float32)
        batch_term = batch.view(-1, 1, 1) * 0.037719
    scale = math.sqrt(2.0 / model_dim)
    dimension = torch.arange(hidden_dim, device=device, dtype=torch.float32).view(
        1, 1, -1
    )
    position = torch.arange(
        cache_len, cache_len + seq_len, device=device, dtype=torch.float32
    ).view(1, -1, 1)
    state = dimension.expand(batch_size, seq_len, hidden_dim).clone()
    state.mul_(0.013579)
    state.add_(position * 0.021713)
    state.add_(batch_term)
    state.add_(0.123457)
    state.sin_()
    state.mul_(43758.5453123)
    state.sub_(state.floor())
    state.clamp_(1e-6, 1.0 - 1e-6)
    state.mul_(2.0).sub_(1.0)
    state.erfinv_()
    state.mul_(scale)
    return state.to(dtype=input_embeds.dtype)


class HuginnMinimal(nn.Module):
    """TP=1 unfused Huginn with MoE layers and diagonal injection."""

    def __init__(self, cfg: HuginnRuntimeConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.model_dim)
        self.rope = RotaryEmbedding(cfg.rope_head_dim, cfg.max_positions, cfg.rope_base)
        self.layers = nn.ModuleList(
            [
                TransformerMoEBlock(
                    layer_id=i,
                    model_dim=cfg.model_dim,
                    num_heads=cfg.num_heads,
                    num_kv_heads=cfg.num_kv_heads,
                    head_dim=cfg.head_dim,
                    rope_head_dim=cfg.rope_head_dim,
                    expert_inter_dim=cfg.expert_inter_dim,
                    num_experts=cfg.num_experts,
                    num_activated_experts=cfg.num_activated_experts,
                    rmsnorm_eps=cfg.rmsnorm_eps,
                    rmsnorm_affine_gain_mode=cfg.rmsnorm_affine_gain_mode,
                    attention_backend=cfg.attention_backend,
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.input_injection = DiagonalInputInjection(cfg.model_dim)
        self.final_norm = GroupRMSNorm(
            cfg.model_dim,
            eps=cfg.rmsnorm_eps,
            affine_gain_mode=cfg.rmsnorm_affine_gain_mode,
        )
        self.output = nn.Linear(cfg.model_dim, cfg.vocab_size, bias=False)
        self.execution_schedule = build_huginn_execution_schedule(
            num_layers=cfg.num_layers,
            prelude_layers=cfg.huginn_prelude_layers,
            recurrent_layers=cfg.huginn_recurrent_layers,
            coda_layers=cfg.huginn_coda_layers,
            loop_times=cfg.loop_times,
        )

    def logical_layer_count(self) -> int:
        return len(self.execution_schedule)

    def _run_layers(
        self,
        layer_ids: range | list[int] | tuple[int, ...],
        hidden: Tensor,
        freqs_cis: Tensor,
        *,
        stage: StageName | None = None,
        iteration: int = 0,
        routing: dict[RoutingIndex, RoutingTrace] | None = None,
        fixed_indices_by_layer: dict[int, Tensor] | None = None,
        fixed_scores_by_layer: dict[int, Tensor] | None = None,
        logit_bias_by_layer: dict[int, Tensor] | None = None,
        capture_indices_by_layer: dict[int, Tensor] | None = None,
        state_trajectory: dict[RoutingIndex, Tensor] | None = None,
    ) -> Tensor:
        for layer_id in layer_ids:
            layer = self.layers[layer_id]
            lid = int(layer_id)
            fixed = (
                fixed_indices_by_layer.get(lid)
                if fixed_indices_by_layer is not None
                else None
            )
            fixed_scores = (
                fixed_scores_by_layer.get(lid)
                if fixed_scores_by_layer is not None
                else None
            )
            logit_bias = (
                logit_bias_by_layer.get(lid)
                if logit_bias_by_layer is not None
                else None
            )
            need_trace = (
                routing is not None
                or capture_indices_by_layer is not None
                or state_trajectory is not None
                or fixed is not None
                or fixed_scores is not None
                or logit_bias is not None
            )
            if need_trace:
                if routing is not None and stage is None:
                    raise ValueError("stage required when collecting routing")
                hidden, trace = layer(
                    hidden,
                    freqs_cis,
                    return_routing=True,
                    fixed_indices=fixed,
                    fixed_scores=fixed_scores,
                    logit_bias=logit_bias,
                )
                if routing is not None:
                    assert stage is not None
                    key = (stage, iteration, lid)
                    if key in routing:
                        raise RuntimeError(
                            f"routing key overwritten: stage={stage} "
                            f"iteration={iteration} layer={lid}"
                        )
                    routing[key] = trace
                if capture_indices_by_layer is not None:
                    capture_indices_by_layer[lid] = trace.indices.detach().clone()
                if state_trajectory is not None:
                    assert stage is not None
                    state_trajectory[(stage, iteration, lid)] = hidden.detach().clone()
            else:
                hidden = layer(hidden, freqs_cis)
        return hidden

    def _recur(
        self,
        state: Tensor,
        input_embeds: Tensor,
        freqs_cis: Tensor,
        *,
        iteration: int,
        start: int | None = None,
        end: int | None = None,
        routing: dict[RoutingIndex, RoutingTrace] | None = None,
        record_boundaries: list[InjectionBoundary] | None = None,
        fixed_indices_by_layer: dict[int, Tensor] | None = None,
        fixed_scores_by_layer: dict[int, Tensor] | None = None,
        logit_bias_by_layer: dict[int, Tensor] | None = None,
        capture_indices_by_layer: dict[int, Tensor] | None = None,
        state_trajectory: dict[RoutingIndex, Tensor] | None = None,
    ) -> Tensor:
        start = self.cfg.loop_start_layer if start is None else start
        end = self.cfg.loop_end_layer if end is None else end
        before = state
        state = self.input_injection(state, input_embeds)
        if record_boundaries is not None:
            record_boundaries.append(
                InjectionBoundary(
                    iteration=iteration,
                    before_injection=before,
                    after_injection=state,
                )
            )
        return self._run_layers(
            range(start, end),
            state,
            freqs_cis,
            stage="recurrent",
            iteration=iteration,
            routing=routing,
            fixed_indices_by_layer=fixed_indices_by_layer,
            fixed_scores_by_layer=fixed_scores_by_layer,
            logit_bias_by_layer=logit_bias_by_layer,
            capture_indices_by_layer=capture_indices_by_layer,
            state_trajectory=state_trajectory,
        )

    def forward(
        self,
        tokens: Tensor,
        *,
        return_intermediates: bool = False,
        freeze_expert_identities_after_first_iteration: bool = False,
        identical_batch_init: bool = False,
    ) -> Tensor | dict[str, Any]:
        """Forward pass.

        When ``freeze_expert_identities_after_first_iteration`` is True (Appendix
        C), recurrence iteration 0 runs natural top-2 routing and stores expert
        identities; iterations 1..T-1 reuse those identities while recomputing
        and renormalizing scores from the current hidden state. Prelude/coda
        always use natural routing.

        ``identical_batch_init=True`` holds recurrent initialization constant
        across batch rows (required for B=1 vs B=2 benign-floor comparisons).
        """
        if tokens.ndim != 2:
            raise ValueError("tokens must be B×L")
        seq_len = tokens.shape[1]
        hidden = self.embed(tokens)
        freqs_cis = self.rope.get_freqs_cis(0, seq_len, hidden.device)
        layer_calls = 0
        routing: dict[RoutingIndex, RoutingTrace] = {}
        boundaries: list[InjectionBoundary] = []
        collect = routing if return_intermediates else None
        bound = boundaries if return_intermediates else None
        frozen_store: dict[int, Tensor] = {}

        hidden = self._run_layers(
            range(self.cfg.loop_start_layer),
            hidden,
            freqs_cis,
            stage="prelude",
            iteration=0,
            routing=collect,
        )
        layer_calls += self.cfg.loop_start_layer
        input_embeds = hidden
        state = hashed_normal_state(
            input_embeds,
            model_dim=self.cfg.model_dim,
            identical_batch_init=identical_batch_init,
        )

        for it in range(self.cfg.loop_times):
            capture = (
                frozen_store
                if freeze_expert_identities_after_first_iteration and it == 0
                else None
            )
            fixed = (
                frozen_store
                if freeze_expert_identities_after_first_iteration and it > 0
                else None
            )
            state = self._recur(
                state,
                input_embeds,
                freqs_cis,
                iteration=it,
                routing=collect,
                record_boundaries=bound,
                fixed_indices_by_layer=fixed,
                capture_indices_by_layer=capture,
            )
            layer_calls += self.cfg.huginn_recurrent_layers

        hidden = self._run_layers(
            range(self.cfg.loop_end_layer, self.cfg.num_layers),
            state,
            freqs_cis,
            stage="coda",
            iteration=0,
            routing=collect,
        )
        layer_calls += self.cfg.huginn_coda_layers
        assert layer_calls == self.logical_layer_count()

        logits = self.output(self.final_norm(hidden)).float()
        if not return_intermediates:
            return logits
        expected_routing = layer_calls  # one MoE trace per logical layer app
        if len(routing) != expected_routing:
            raise RuntimeError(
                f"expected {expected_routing} routing traces, got {len(routing)}"
            )
        return {
            "logits": logits,
            "hidden": hidden,
            "input_embeds": input_embeds,
            "routing": routing,
            "injection_boundaries": boundaries,
            "layer_calls": layer_calls,
            "freqs_cis": freqs_cis,
            "state_after_recurrences": state,
            "identical_batch_init": identical_batch_init,
            "frozen_expert_identities": (
                {k: v.detach().cpu() for k, v in frozen_store.items()}
                if freeze_expert_identities_after_first_iteration
                else None
            ),
        }

    def build_prefix_cache(
        self,
        tokens: Tensor,
        *,
        kind: str,
        completed_recurrences: int | None = None,
    ) -> PrefixCache:
        """Run prelude + ``completed_recurrences`` loops; cache pre-injection state.

        Does **not** run a redundant full forward.
        """
        if kind not in {"h1_three_layer", "h2_full_tail"}:
            raise ValueError(f"unknown cache kind: {kind}")
        if tokens.ndim != 2:
            raise ValueError("tokens must be B×L")
        hidden = self.embed(tokens)
        seq_len = tokens.shape[1]
        freqs_cis = self.rope.get_freqs_cis(0, seq_len, hidden.device)
        hidden = self._run_layers(range(self.cfg.loop_start_layer), hidden, freqs_cis)
        input_embeds = hidden
        state = hashed_normal_state(input_embeds, model_dim=self.cfg.model_dim)
        n = (
            completed_recurrences
            if completed_recurrences is not None
            else (0 if kind == "h1_three_layer" else self.cfg.loop_times // 2)
        )
        if n < 0 or n > self.cfg.loop_times:
            raise ValueError("completed_recurrences out of range")
        # H1 measurement is the *next* recurrence window; not defined after the
        # final completed recurrence (== loop_times).
        if kind == "h1_three_layer" and n >= self.cfg.loop_times:
            raise ValueError(
                "H1 continuation beyond final recurrence "
                f"(completed_recurrences={n}, loop_times={self.cfg.loop_times})"
            )
        for it in range(n):
            state = self._recur(state, input_embeds, freqs_cis, iteration=it)
        return PrefixCache(
            hidden=state,
            input_embeds=input_embeds,
            freqs_cis=freqs_cis,
            completed_recurrences=n,
            seq_len=seq_len,
            kind=kind,
        )

    def replicate_prefix_cache(
        self, cache: PrefixCache, batch_size: int
    ) -> PrefixCache:
        """Expand a B=1 cache to ``batch_size`` rows with identical states."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if cache.hidden.shape[0] != 1:
            raise ValueError("replicate_prefix_cache requires a B=1 source cache")
        return PrefixCache(
            hidden=cache.hidden.expand(batch_size, -1, -1).contiguous(),
            input_embeds=cache.input_embeds.expand(batch_size, -1, -1).contiguous(),
            freqs_cis=cache.freqs_cis,
            completed_recurrences=cache.completed_recurrences,
            seq_len=cache.seq_len,
            kind=cache.kind,
        )

    def continue_from_cache(
        self,
        cache: PrefixCache,
        *,
        h1_measurement_layers: int = 3,
        return_routing: bool = False,
        compute_logits: bool = True,
    ) -> Tensor | dict[str, Any]:
        """Continue from prefix cache; preserves original sequence length.

        For H1 scientific use, set ``compute_logits=False`` and
        ``return_routing=True`` to obtain window state + routing without the
        output head.
        """
        if cache.seq_len != cache.hidden.shape[1]:
            raise ValueError("sequence length must match cached hidden")
        state = cache.hidden
        input_embeds = cache.input_embeds
        freqs_cis = cache.freqs_cis
        routing: dict[RoutingIndex, RoutingTrace] = {}
        boundaries: list[InjectionBoundary] = []

        if cache.kind == "h1_three_layer":
            if cache.completed_recurrences >= self.cfg.loop_times:
                raise ValueError(
                    "H1 continuation beyond final recurrence "
                    f"(completed_recurrences={cache.completed_recurrences}, "
                    f"loop_times={self.cfg.loop_times})"
                )
            start = self.cfg.loop_start_layer
            end = start + h1_measurement_layers
            if end > self.cfg.loop_end_layer:
                raise ValueError("h1_measurement_layers exceeds recurrent span")
            iteration = cache.completed_recurrences
            before = state
            state = self.input_injection(state, input_embeds)
            boundaries.append(
                InjectionBoundary(
                    iteration=iteration,
                    before_injection=before,
                    after_injection=state,
                )
            )
            collect = routing if return_routing else None
            state = self._run_layers(
                range(start, end),
                state,
                freqs_cis,
                stage="recurrent",
                iteration=iteration,
                routing=collect,
            )
            if not compute_logits and not return_routing:
                return state
            result: dict[str, Any] = {
                "hidden": state,
                "injection_boundaries": boundaries,
                "seq_len": cache.seq_len,
            }
            if return_routing:
                result["routing"] = routing
            if compute_logits:
                result["logits"] = self.output(self.final_norm(state)).float()
                if not return_routing and compute_logits:
                    return result["logits"]
            return result

        # H2 full tail
        for it in range(cache.completed_recurrences, self.cfg.loop_times):
            state = self._recur(
                state,
                input_embeds,
                freqs_cis,
                iteration=it,
                routing=routing if return_routing else None,
                record_boundaries=boundaries if return_routing else None,
            )
        hidden = self._run_layers(
            range(self.cfg.loop_end_layer, self.cfg.num_layers),
            state,
            freqs_cis,
            stage="coda",
            iteration=0,
            routing=routing if return_routing else None,
        )
        logits = self.output(self.final_norm(hidden)).float()
        if not return_routing and compute_logits:
            return logits
        out: dict[str, Any] = {
            "logits": logits,
            "hidden": hidden,
            "seq_len": cache.seq_len,
        }
        if return_routing:
            out["routing"] = routing
            out["injection_boundaries"] = boundaries
        return out

    def h1_three_layer_reference(
        self,
        tokens: Tensor,
        *,
        h1_measurement_layers: int = 3,
        completed_recurrences: int = 0,
        return_routing: bool = False,
        compute_logits: bool = True,
    ) -> Tensor | dict[str, Any]:
        """Independent uncached H1 window after ``completed_recurrences`` loops."""
        if tokens.ndim != 2:
            raise ValueError("tokens must be B×L")
        start = self.cfg.loop_start_layer
        end = start + h1_measurement_layers
        if end > self.cfg.loop_end_layer:
            raise ValueError("h1_measurement_layers exceeds recurrent span")
        if completed_recurrences < 0:
            raise ValueError("completed_recurrences out of range")
        if completed_recurrences >= self.cfg.loop_times:
            raise ValueError(
                "H1 continuation beyond final recurrence "
                f"(completed_recurrences={completed_recurrences}, "
                f"loop_times={self.cfg.loop_times})"
            )
        hidden = self.embed(tokens)
        seq_len = tokens.shape[1]
        freqs_cis = self.rope.get_freqs_cis(0, seq_len, hidden.device)
        hidden = self._run_layers(range(start), hidden, freqs_cis)
        input_embeds = hidden
        state = hashed_normal_state(input_embeds, model_dim=self.cfg.model_dim)
        routing: dict[RoutingIndex, RoutingTrace] = {}
        boundaries: list[InjectionBoundary] = []
        for it in range(completed_recurrences):
            state = self._recur(
                state,
                input_embeds,
                freqs_cis,
                iteration=it,
                routing=routing if return_routing else None,
                record_boundaries=boundaries if return_routing else None,
            )
        before = state
        state = self.input_injection(state, input_embeds)
        boundaries.append(
            InjectionBoundary(
                iteration=completed_recurrences,
                before_injection=before,
                after_injection=state,
            )
        )
        state = self._run_layers(
            range(start, end),
            state,
            freqs_cis,
            stage="recurrent",
            iteration=completed_recurrences,
            routing=routing if return_routing else None,
        )
        if not compute_logits and not return_routing:
            return state
        result: dict[str, Any] = {
            "hidden": state,
            "injection_boundaries": boundaries,
            "seq_len": seq_len,
        }
        if return_routing:
            result["routing"] = routing
        if compute_logits:
            result["logits"] = self.output(self.final_norm(state)).float()
            if not return_routing:
                return result["logits"]
        return result
