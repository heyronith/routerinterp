"""Minimal Huginn forward — source-faithful schedule and state init."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from routerinterp.models.schedule import build_huginn_execution_schedule
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.injection import DiagonalInputInjection
from routerinterp.runtime.layers import TransformerMoEBlock
from routerinterp.runtime.norms import GroupRMSNorm
from routerinterp.runtime.rope import RotaryEmbedding


@dataclass
class PrefixCache:
    """Activations after a shared prefix boundary for continuation.

    H1 three-layer: store state after injection at a recurrence boundary, then
    run only ``measurement_layers`` (default first 3 recurrent layers).
    H2 full-tail: store state after a completed recurrence index, then finish
    remaining loop iterations + coda at the original sequence length.
    """

    hidden: Tensor
    input_embeds: Tensor  # prelude output e for injection
    freqs_cis: Tensor
    completed_recurrences: int
    seq_len: int
    kind: str  # "h1_three_layer" | "h2_full_tail"


def hashed_normal_state(
    input_embeds: Tensor,
    *,
    model_dim: int,
    cache_len: int = 0,
) -> Tensor:
    """Deterministic eval init — xLLM Huginn._hashed_normal_state.

    batch_term = batch_index * 0.037719 (B=1 ⇒ 0).
    """
    batch_size, seq_len, hidden_dim = input_embeds.shape
    if hidden_dim != model_dim:
        raise ValueError("hidden_dim must equal model_dim at TP=1")
    device = input_embeds.device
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
        self.rope = RotaryEmbedding(
            cfg.rope_head_dim, cfg.max_positions, cfg.rope_base
        )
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
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.input_injection = DiagonalInputInjection(cfg.model_dim)
        self.final_norm = GroupRMSNorm(cfg.model_dim, eps=cfg.rmsnorm_eps)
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
        collect_routing: dict[int, Any] | None = None,
    ) -> Tensor:
        for layer_id in layer_ids:
            layer = self.layers[layer_id]
            if collect_routing is not None:
                hidden, trace = layer(
                    hidden, freqs_cis, return_routing=True
                )
                collect_routing[layer_id] = trace
            else:
                hidden = layer(hidden, freqs_cis)
        return hidden

    def _recur(
        self,
        state: Tensor,
        input_embeds: Tensor,
        freqs_cis: Tensor,
        *,
        start: int | None = None,
        end: int | None = None,
        collect_routing: dict[int, Any] | None = None,
    ) -> Tensor:
        start = self.cfg.loop_start_layer if start is None else start
        end = self.cfg.loop_end_layer if end is None else end
        state = self.input_injection(state, input_embeds)
        return self._run_layers(
            range(start, end), state, freqs_cis, collect_routing=collect_routing
        )

    def forward(
        self,
        tokens: Tensor,
        *,
        return_intermediates: bool = False,
    ) -> Tensor | dict[str, Any]:
        if tokens.ndim != 2:
            raise ValueError("tokens must be B×L")
        bsz, seq_len = tokens.shape
        hidden = self.embed(tokens)
        freqs_cis = self.rope.get_freqs_cis(0, seq_len, hidden.device)
        layer_calls = 0
        routing: dict[int, Any] = {}

        # Prelude
        hidden = self._run_layers(
            range(self.cfg.loop_start_layer),
            hidden,
            freqs_cis,
            collect_routing=routing if return_intermediates else None,
        )
        layer_calls += self.cfg.loop_start_layer
        input_embeds = hidden
        state = hashed_normal_state(input_embeds, model_dim=self.cfg.model_dim)

        # Recurrences
        for _ in range(self.cfg.loop_times):
            state = self._recur(
                state,
                input_embeds,
                freqs_cis,
                collect_routing=routing if return_intermediates else None,
            )
            layer_calls += self.cfg.huginn_recurrent_layers

        # Coda
        hidden = self._run_layers(
            range(self.cfg.loop_end_layer, self.cfg.num_layers),
            state,
            freqs_cis,
            collect_routing=routing if return_intermediates else None,
        )
        layer_calls += self.cfg.huginn_coda_layers
        assert layer_calls == self.logical_layer_count()

        logits = self.output(self.final_norm(hidden)).float()
        if not return_intermediates:
            return logits
        return {
            "logits": logits,
            "hidden": hidden,
            "input_embeds": input_embeds,
            "routing": routing,
            "layer_calls": layer_calls,
            "freqs_cis": freqs_cis,
        }

    def build_prefix_cache(
        self,
        tokens: Tensor,
        *,
        kind: str,
        completed_recurrences: int | None = None,
    ) -> PrefixCache:
        """Run through prelude + ``completed_recurrences`` full loops; cache state."""
        if kind not in {"h1_three_layer", "h2_full_tail"}:
            raise ValueError(f"unknown cache kind: {kind}")
        out = self.forward(tokens, return_intermediates=True)
        assert isinstance(out, dict)
        # Recompute cache point more carefully for partial recurrences.
        hidden = self.embed(tokens)
        seq_len = tokens.shape[1]
        freqs_cis = self.rope.get_freqs_cis(0, seq_len, hidden.device)
        hidden = self._run_layers(
            range(self.cfg.loop_start_layer), hidden, freqs_cis
        )
        input_embeds = hidden
        state = hashed_normal_state(input_embeds, model_dim=self.cfg.model_dim)
        n = (
            completed_recurrences
            if completed_recurrences is not None
            else (0 if kind == "h1_three_layer" else self.cfg.loop_times // 2)
        )
        if n < 0 or n > self.cfg.loop_times:
            raise ValueError("completed_recurrences out of range")
        for _ in range(n):
            state = self._recur(state, input_embeds, freqs_cis)
        return PrefixCache(
            hidden=state,
            input_embeds=input_embeds,
            freqs_cis=freqs_cis,
            completed_recurrences=n,
            seq_len=seq_len,
            kind=kind,
        )

    def continue_from_cache(
        self,
        cache: PrefixCache,
        *,
        h1_measurement_layers: int = 3,
    ) -> Tensor:
        """Continue from prefix cache; preserves original sequence length."""
        if cache.seq_len != cache.hidden.shape[1]:
            raise ValueError("sequence length must match cached hidden")
        state = cache.hidden
        input_embeds = cache.input_embeds
        freqs_cis = cache.freqs_cis
        if cache.kind == "h1_three_layer":
            start = self.cfg.loop_start_layer
            end = start + h1_measurement_layers
            if end > self.cfg.loop_end_layer:
                raise ValueError("h1_measurement_layers exceeds recurrent span")
            state = self.input_injection(state, input_embeds)
            state = self._run_layers(range(start, end), state, freqs_cis)
            # H1 window readout (state→logits helper for EQ tests; science uses state).
            return self.output(self.final_norm(state)).float()
        # H2 full tail: finish remaining recurrences + coda.
        for _ in range(cache.completed_recurrences, self.cfg.loop_times):
            state = self._recur(state, input_embeds, freqs_cis)
        hidden = self._run_layers(
            range(self.cfg.loop_end_layer, self.cfg.num_layers),
            state,
            freqs_cis,
        )
        return self.output(self.final_norm(hidden)).float()

    def h1_three_layer_reference(
        self,
        tokens: Tensor,
        *,
        h1_measurement_layers: int = 3,
    ) -> Tensor:
        """Independent uncached H1 window (prelude + init + injection + N layers)."""
        if tokens.ndim != 2:
            raise ValueError("tokens must be B×L")
        start = self.cfg.loop_start_layer
        end = start + h1_measurement_layers
        if end > self.cfg.loop_end_layer:
            raise ValueError("h1_measurement_layers exceeds recurrent span")
        hidden = self.embed(tokens)
        seq_len = tokens.shape[1]
        freqs_cis = self.rope.get_freqs_cis(0, seq_len, hidden.device)
        hidden = self._run_layers(range(start), hidden, freqs_cis)
        input_embeds = hidden
        state = hashed_normal_state(input_embeds, model_dim=self.cfg.model_dim)
        state = self.input_injection(state, input_embeds)
        state = self._run_layers(range(start, end), state, freqs_cis)
        return self.output(self.final_norm(state)).float()
