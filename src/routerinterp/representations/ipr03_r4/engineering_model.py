"""Instrumented engineering models for P2-F1 / P2-F2.

Production uses Path-C + T007 ``run_causal_condition``. CI uses a tiny
torch fixture that still derives A–D masses from executed forwards — never
from caller-supplied constants.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.engineering_gates import (
    expert_targeted_direction,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (
    match_controls_on_realized_norm,
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import (
    abcd_comparison_metrics,
    isotropic_controls,
    reinjection_survival,
)
from routerinterp.representations.ipr03_r4.spec import (
    ABCD_CONDITIONS_PER_PACK,
    MIN_CONDITION_FORWARDS,
    MIN_ENGINEERING_PACKS,
    N_ISOTROPIC_CONTROLS_P2F1,
    P2F1_MIN_DOSES,
    P2F1_MIN_PROMPTS,
)

ROUTING_STAGES = frozenset({"prelude", "recurrent", "coda"})


def parse_routing_index(key: Any) -> tuple[str, int, int]:
    """Interpret runtime RoutingIndex as (stage, iteration, physical_layer_id)."""
    if not isinstance(key, tuple) or len(key) != 3:
        raise PreflightError(f"malformed RoutingIndex {key!r}; expected 3-tuple")
    stage, iteration, layer = key
    if not isinstance(stage, str) or stage not in ROUTING_STAGES:
        raise PreflightError(f"malformed RoutingIndex stage in {key!r}")
    if isinstance(iteration, bool) or not isinstance(iteration, int):
        raise PreflightError(f"malformed RoutingIndex iteration in {key!r}")
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise PreflightError(f"malformed RoutingIndex physical layer in {key!r}")
    return stage, int(iteration), int(layer)


def _token_vector(state: Any, token_position: int) -> Any:
    import torch

    if not isinstance(state, torch.Tensor) or state.ndim != 3:
        raise PreflightError("carried state must be a B×L×D tensor")
    if int(state.shape[0]) != 1:
        raise PreflightError("carried state batch size must be 1")
    if token_position < 0 or token_position >= int(state.shape[1]):
        raise PreflightError("token position outside captured state")
    return state[0, token_position, :].detach()


def realized_from_intervention_tensors(
    pre: Any,
    post: Any,
    requested_delta: Any,
) -> dict[str, Any]:
    """Realized δ is the BF16 difference of actual post and pre intervention tensors."""
    import torch

    from routerinterp.representations.ipr03_r2.spec import (
        REALIZED_COSINE_MIN,
        REALIZED_NORM_RATIO_MIN,
    )

    pre_bf = pre.detach().to(dtype=torch.bfloat16).float().cpu().numpy()
    post_bf = post.detach().to(dtype=torch.bfloat16).float().cpu().numpy()
    realized = (post_bf.astype(np.float64) - pre_bf.astype(np.float64)).reshape(-1)
    req = np.asarray(requested_delta, dtype=np.float64).reshape(-1)
    if req.shape != realized.shape:
        raise PreflightError(
            f"requested delta dim {req.shape[0]} != "
            f"intervention dim {realized.shape[0]}"
        )
    req_n = float(np.linalg.norm(req))
    real_n = float(np.linalg.norm(realized))
    ratio = real_n / req_n if req_n > 0 else 0.0
    cos = (
        float(np.dot(req, realized) / (req_n * real_n))
        if req_n > 0 and real_n > 0
        else 0.0
    )
    return {
        "ok": True,
        "backend": "actual_pre_post_intervention_tensors_bf16",
        "definition": "modified_bf16_state_minus_original_bf16_state",
        "requested_norm": req_n,
        "realized_norm": real_n,
        "realized_over_requested": ratio,
        "directional_cosine": cos,
        "accepted_dose": bool(
            ratio >= REALIZED_NORM_RATIO_MIN and cos >= REALIZED_COSINE_MIN
        ),
        "thresholds": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "realized_vector": realized.tolist(),
        "source_tensors": ["pre_intervention_state", "post_intervention_state"],
    }


def dense_routing_profile(
    routing: dict[Any, Any],
    *,
    iteration: int,
    layers: tuple[int, ...],
    token_position: int,
    n_experts: int,
) -> np.ndarray:
    """Dense expert weights at the last story token, including unselected zeros."""
    found: dict[int, np.ndarray] = {}
    for key, trace in routing.items():
        stage, it, layer = parse_routing_index(key)
        if stage != "recurrent" or it != int(iteration) or layer not in layers:
            continue
        indices = trace.indices.detach().cpu().numpy()
        scores = trace.scores.detach().float().cpu().numpy()
        if indices.ndim != 3 or scores.shape != indices.shape:
            raise PreflightError(f"routing trace shape invalid at {key!r}")
        if token_position >= indices.shape[1]:
            raise PreflightError(f"token position missing from routing trace {key!r}")
        vec = np.zeros(n_experts, dtype=np.float64)
        for expert, score in zip(
            indices[0, token_position].reshape(-1),
            scores[0, token_position].reshape(-1),
            strict=True,
        ):
            expert_id = int(expert)
            if expert_id < 0 or expert_id >= n_experts:
                raise PreflightError(f"expert index {expert_id} outside {n_experts}")
            vec[expert_id] = float(score)
        found[layer] = vec
    missing = [layer for layer in layers if layer not in found]
    if missing:
        raise PreflightError(
            f"routing window missing recurrent iteration {iteration} layers {missing}"
        )
    return np.stack([found[layer] for layer in layers], axis=0)


def _injection_at(pack: Any, boundary_iteration: int) -> Any:
    matches = [
        rec
        for rec in pack.injection_records
        if int(rec.iteration) == int(boundary_iteration)
    ]
    if len(matches) != 1:
        raise PreflightError(
            f"expected one injection boundary at iteration {boundary_iteration}, "
            f"found {len(matches)}"
        )
    return matches[0]


def reinjection_at_boundary(
    baseline: Any,
    intervened: Any,
    *,
    boundary_iteration: int,
    token_position: int,
) -> dict[str, Any]:
    """Survival of the intervention across the next input-injection boundary."""
    import torch

    a = _injection_at(baseline, boundary_iteration)
    b = _injection_at(intervened, boundary_iteration)
    before = (
        _token_vector(b.before_injection, token_position).float()
        - _token_vector(a.before_injection, token_position).float()
    )
    after = (
        _token_vector(b.after_injection, token_position).float()
        - _token_vector(a.after_injection, token_position).float()
    )
    retained = (
        _token_vector(b.retained_contribution, token_position).float()
        - _token_vector(a.retained_contribution, token_position).float()
    )
    before_norm = float(torch.linalg.vector_norm(before).item())
    after_norm = float(torch.linalg.vector_norm(after).item())
    retained_norm = float(torch.linalg.vector_norm(retained).item())
    result = reinjection_survival(before_norm, after_norm)
    result.update(
        {
            "boundary_iteration": int(boundary_iteration),
            "token_position": int(token_position),
            "boundary": "input_injection_before_and_after",
            "retained_contribution_delta_norm": retained_norm,
            "retained_matches_after_injection": bool(
                abs(retained_norm - after_norm) <= 1e-3 * max(after_norm, 1.0)
                or abs(retained_norm - after_norm) <= 1e-3
            ),
        }
    )
    return result


class EngineeringModel(Protocol):
    """Minimal surface every engineering backend must expose."""

    cfg: Any
    n_condition_forwards: int

    def parameters(self): ...

    def run_abcd_pack(
        self,
        *,
        tokens: Any,
        direction: np.ndarray,
        dose: float,
        prompt_index: int,
        relative_dose: float | None = None,
    ) -> dict[str, Any]:
        """Execute conditions A–D; return masses and reinjection from ops."""
        ...


@dataclass
class InstrumentedTorchFixture:
    """CI fixture: each A–D condition is a real ``__call__`` / forward.

    Expert masses are functions of the live parameter state, tokens, direction,
    and dose — changing weights changes outputs. No payload mass injection.
    """

    dim: int = 32
    n_experts: int = 25
    seed: int = 0
    n_condition_forwards: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _param: Any = field(init=False, repr=False)
    cfg: Any = field(init=False)

    def __post_init__(self) -> None:
        import torch

        self._rng = np.random.Generator(np.random.PCG64(self.seed))
        self.cfg = type(
            "Cfg", (), {"model_dim": self.dim, "num_experts": self.n_experts}
        )()
        # Nonzero learnable state so weight changes alter masses
        self._param = torch.nn.Parameter(
            torch.tensor(self._rng.normal(size=self.dim), dtype=torch.float32)
        )
        self._module = torch.nn.ParameterList([self._param])

    def parameters(self):
        yield self._param

    def __call__(self, tokens: Any = None, **kwargs: Any) -> Any:
        import torch

        del kwargs
        self.n_condition_forwards += 1
        # Deterministic forward from parameters + optional token fingerprint
        p = self._param.detach().float()
        tok_scale = 1.0
        if tokens is not None:
            t = torch.as_tensor(tokens, dtype=torch.float32).reshape(-1)
            tok_scale = 1.0 + float(t[:8].sum().item()) * 1e-3
        hidden = p * tok_scale
        return hidden

    def run_abcd_pack(
        self,
        *,
        tokens: Any,
        direction: np.ndarray,
        dose: float,
        prompt_index: int,
        relative_dose: float | None = None,
    ) -> dict[str, Any]:
        import torch

        d = np.asarray(direction, dtype=np.float64).reshape(-1)
        if d.shape[0] != self.dim:
            raise PreflightError(f"direction dim {d.shape[0]} != model dim {self.dim}")
        # Carried state from a real forward
        state = self(tokens)
        original = state.detach().float()
        applied_dose = float(dose)
        if relative_dose is not None:
            applied_dose = float(relative_dose) * float(
                np.linalg.norm(original.numpy())
            )
        requested = torch.as_tensor(d * applied_dose, dtype=torch.float32)
        realized = realized_bf16_perturbation(original, requested)
        realized["applied_absolute_dose"] = float(applied_dose)
        if relative_dose is not None:
            realized["relative_dose"] = float(relative_dose)
        realized_vec = np.asarray(realized["realized_vector"], dtype=np.float64)

        masses: dict[str, float] = {}
        post_norms: dict[str, float] = {}
        for cond in ("A", "B", "C", "D"):
            # Each condition is an independent forward (A–D)
            h = self(tokens)
            base = h.detach().float().numpy()
            # Condition-specific mixing from realized δ (hook-analogue)
            if cond == "A":
                mix = base
            elif cond == "B":
                mix = base + realized_vec * (1.0 + 0.01 * prompt_index)
            elif cond == "C":
                mix = base + realized_vec * 0.25
            else:  # D
                mix = base + realized_vec * 0.55
            # Expert mass for target expert 0: softmax-like projection
            logits = (
                mix[: self.n_experts]
                if mix.shape[0] >= self.n_experts
                else np.pad(mix, (0, self.n_experts - mix.shape[0]))
            )
            e = np.exp(logits - logits.max())
            probs = e / e.sum()
            masses[cond] = float(probs[0])
            # Reinjection survival measured as post-forward norm of δ contribution
            post_norms[cond] = float(np.linalg.norm(mix - base) + 1e-8)

        return {
            "expert_mass": masses,
            "reinjection_post_norm": float(post_norms["B"]),
            "realized": realized,
            "carried_state": original.numpy().tolist(),
            "reinjection": reinjection_survival(
                float(realized["realized_norm"]), float(post_norms["B"])
            ),
            "n_condition_forwards_in_pack": ABCD_CONDITIONS_PER_PACK,
            "source": "instrumented_torch_fixture_forwards",
        }

    def capture_condition_a(
        self,
        *,
        tokens: Any,
        prompt_index: int = 0,
    ) -> dict[str, Any]:
        del prompt_index
        state = self(tokens)
        carried = state.detach().float().cpu().numpy().tolist()
        return {
            "condition": "A",
            "carried_state": carried,
            "source": "instrumented_torch_fixture_condition_a",
        }


@dataclass
class PathCEngineeringAdapter:
    """Production adapter: Path-C Huginn + T007 causal conditions."""

    model: Any
    load_meta: dict[str, Any]
    n_condition_forwards: int = 0
    clamp_layers: tuple[int, ...] = (8, 9, 10)
    intervention_iteration: int = 0
    allow_cpu_fixture: bool = False
    target_expert: int = 0
    token_policy: str = "last_story_token"

    @property
    def cfg(self) -> Any:
        return self.model.cfg

    def parameters(self):
        return self.model.parameters()

    def measurement_layers(self) -> tuple[int, ...]:
        from routerinterp.instrumentation.geometry import (
            assert_intervention_window,
            is_cpu_fixture_model,
        )

        if is_cpu_fixture_model(self.model):
            if not self.allow_cpu_fixture:
                raise PreflightError(
                    "miniature Huginn fixture is not permitted "
                    "on the production adapter"
                )
            window = assert_intervention_window(
                self.model,
                intervention_iteration=self.intervention_iteration,
            )
            return tuple(int(x) for x in window["primary_measurement_layers"])
        return tuple(self.clamp_layers)

    def run_abcd_pack(
        self,
        *,
        tokens: Any,
        direction: np.ndarray,
        dose: float,
        prompt_index: int,
        story_token_index: int | None = None,
        relative_dose: float | None = None,
    ) -> dict[str, Any]:
        import torch

        from routerinterp.instrumentation.conditions import run_causal_condition
        from routerinterp.instrumentation.hooks import snapshot_routing

        del prompt_index
        if self.token_policy != "last_story_token":
            raise PreflightError(f"unsupported token policy {self.token_policy!r}")
        with torch.inference_mode():
            return self._run_abcd_pack_inference(
                tokens=tokens,
                direction=direction,
                dose=dose,
                story_token_index=story_token_index,
                run_causal_condition=run_causal_condition,
                snapshot_routing=snapshot_routing,
                relative_dose=relative_dose,
            )

    def _run_abcd_pack_inference(
        self,
        *,
        tokens: Any,
        direction: np.ndarray,
        dose: float,
        story_token_index: int | None,
        run_causal_condition: Any,
        snapshot_routing: Any,
        relative_dose: float | None = None,
    ) -> dict[str, Any]:
        import torch

        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        tok = torch.as_tensor(tokens, device=device)
        if tok.ndim == 1:
            tok = tok.unsqueeze(0)
        if tok.ndim != 2 or int(tok.shape[0]) != 1:
            raise PreflightError("A–D pack requires token tensor with batch size 1")
        seq_len = int(tok.shape[1])
        token_pos = seq_len - 1 if story_token_index is None else int(story_token_index)
        if token_pos < 0 or token_pos >= seq_len:
            raise PreflightError(f"last story token index {token_pos} outside sequence")
        token_positions = [token_pos]

        d = np.asarray(direction, dtype=np.float64).reshape(-1)
        dim = int(self.model.cfg.model_dim)
        if d.shape[0] != dim:
            raise PreflightError(f"direction dim {d.shape[0]} != model dim {dim}")
        layers = self.measurement_layers()

        def _run_condition(
            cond: str,
            *,
            delta: Any = None,
            baseline_routing: Any = None,
            replay_routing: Any = None,
        ) -> Any:
            kwargs: dict[str, Any] = {
                "condition": cond,
                "intervention_iteration": self.intervention_iteration,
                "token_positions": token_positions,
                "allow_cpu_fixture": self.allow_cpu_fixture,
                "load_meta": self.load_meta,
            }
            if cond in ("B", "C"):
                kwargs["representation_delta"] = delta
            if cond == "C":
                kwargs["baseline_routing"] = baseline_routing
                kwargs["clamp_mode"] = "indices_and_weights"
            if cond == "D":
                kwargs["replay_routing"] = replay_routing
                kwargs["clamp_mode"] = "indices_and_weights"
            pack = run_causal_condition(self.model, tok, **kwargs)
            self.n_condition_forwards += 1
            return pack

        packs: dict[str, Any] = {}
        packs["A"] = _run_condition("A")
        baseline_routing = snapshot_routing(packs["A"].routing)
        it = int(self.intervention_iteration)
        pre_states = packs["A"].extras.get("end_of_core_pre_intervention") or {}
        if it not in pre_states:
            raise PreflightError(
                f"carried state missing at selected intervention iteration {it}"
            )
        carried = _token_vector(pre_states[it], token_pos)
        applied_dose = float(dose)
        if relative_dose is not None:
            applied_dose = float(relative_dose) * float(
                torch.linalg.vector_norm(carried.float()).item()
            )
        requested = d * applied_dose
        delta = torch.as_tensor(requested, device=device, dtype=dtype)
        packs["B"] = _run_condition("B", delta=delta)
        replay_routing = snapshot_routing(packs["B"].routing)
        packs["C"] = _run_condition(
            "C", delta=delta, baseline_routing=baseline_routing
        )
        packs["D"] = _run_condition("D", replay_routing=replay_routing)

        meta = packs["B"].extras.get("intervention_meta") or {}
        if not meta:
            raise PreflightError("condition B did not record intervention tensors")
        if list(meta.get("token_positions") or []) != token_positions:
            raise PreflightError(
                "intervention token positions do not match locked last_story_token"
            )
        if packs["B"].intervention_iteration != it:
            raise PreflightError(
                "condition B intervention iteration differs from selected iteration"
            )
        pre_tensor = meta.get("pre_intervention_state")
        post_tensor = meta.get("post_intervention_state")
        if pre_tensor is None or post_tensor is None:
            raise PreflightError("intervention metadata lacks pre/post tensors")
        pre_token = _token_vector(pre_tensor, token_pos)
        post_token = _token_vector(post_tensor, token_pos)
        if not torch.equal(pre_token, carried):
            raise PreflightError(
                "intervention pre-state differs from carried state "
                "at selected iteration"
            )
        realized = realized_from_intervention_tensors(pre_token, post_token, requested)
        realized["applied_absolute_dose"] = float(applied_dose)
        if relative_dose is not None:
            realized["relative_dose"] = float(relative_dose)
        meta_c = packs["C"].extras.get("intervention_meta") or {}
        condition_c_realization = None
        if (
            meta_c.get("pre_intervention_state") is not None
            and meta_c.get("post_intervention_state") is not None
        ):
            condition_c_realization = realized_from_intervention_tensors(
                _token_vector(meta_c["pre_intervention_state"], token_pos),
                _token_vector(meta_c["post_intervention_state"], token_pos),
                requested,
            )
            condition_c_realization.pop("realized_vector", None)
        realized.pop("realized_vector", None)

        n_experts = int(self.model.cfg.num_experts)
        profiles: dict[str, list[list[float]]] = {}
        expert_mass: dict[str, float] = {}
        for cond in ("A", "B", "C", "D"):
            profile = dense_routing_profile(
                packs[cond].routing,
                iteration=it + 1,
                layers=layers,
                token_position=token_pos,
                n_experts=n_experts,
            )
            profiles[cond] = profile.tolist()
            if not 0 <= int(self.target_expert) < n_experts:
                raise PreflightError(f"target expert {self.target_expert} out of range")
            expert_mass[cond] = float(profile[:, int(self.target_expert)].mean())

        routing_reproduction = {
            "condition_C_matches_condition_A": profiles["C"] == profiles["A"],
            "condition_D_matches_condition_B": profiles["D"] == profiles["B"],
            "measurement_iteration": it + 1,
            "measurement_layers": list(layers),
            "condition_C_override_sites": [
                list(site)
                for site in packs["C"].extras.get("overrides_applied_sites") or []
            ],
            "condition_D_override_sites": [
                list(site)
                for site in packs["D"].extras.get("overrides_applied_sites") or []
            ],
        }
        routing_reproduction["ok"] = bool(
            routing_reproduction["condition_C_matches_condition_A"]
            and routing_reproduction["condition_D_matches_condition_B"]
        )

        reinj = reinjection_at_boundary(
            packs["A"],
            packs["B"],
            boundary_iteration=it + 1,
            token_position=token_pos,
        )
        return {
            "expert_mass": expert_mass,
            "expert_weight_profiles": profiles,
            "reinjection_post_norm": reinj["post_reinjection_realized_norm"],
            "reinjection": reinj,
            "realized": realized,
            "condition_C_realization": condition_c_realization,
            "routing_reproduction": routing_reproduction,
            "carried_state": carried.detach().float().cpu().numpy().tolist(),
            "intervention_iteration": it,
            "target_expert": int(self.target_expert),
            "token_positions": token_positions,
            "token_policy": self.token_policy,
            "measurement_layers": list(layers),
            "n_condition_forwards_in_pack": ABCD_CONDITIONS_PER_PACK,
            "source": "path_c_run_causal_condition",
            "inference_mode": True,
        }

    def capture_condition_a(
        self,
        *,
        tokens: Any,
        prompt_index: int = 0,
        story_token_index: int | None = None,
    ) -> dict[str, Any]:
        import torch

        from routerinterp.instrumentation.conditions import run_causal_condition

        del prompt_index
        with torch.inference_mode():
            device = next(self.model.parameters()).device
            tok = torch.as_tensor(tokens, device=device)
            if tok.ndim == 1:
                tok = tok.unsqueeze(0)
            seq_len = int(tok.shape[1])
            token_pos = (
                seq_len - 1 if story_token_index is None else int(story_token_index)
            )
            pack = run_causal_condition(
                self.model,
                tok,
                condition="A",
                intervention_iteration=self.intervention_iteration,
                token_positions=[token_pos],
                allow_cpu_fixture=self.allow_cpu_fixture,
                load_meta=self.load_meta,
            )
            self.n_condition_forwards += 1
            pre_states = pack.extras.get("end_of_core_pre_intervention") or {}
            iteration = int(self.intervention_iteration)
            if iteration not in pre_states:
                raise PreflightError(
                    "condition A did not return the authentic carried state"
                )
            carried = _token_vector(pre_states[iteration], token_pos)
            return {
                "condition": "A",
                "carried_state": carried.detach().float().cpu().numpy().tolist(),
                "token_positions": [token_pos],
                "intervention_iteration": iteration,
                "source": "path_c_condition_a",
            }


def bind_path_c_checkpoint_provenance(
    artifact_dir: Any,
    load_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Bind verified artifact provenance using the T008 checkpoint binding.

    The checkpoint ID and manifest SHA come from the verified artifact
    manifest. The hub revision comes from ``PROVENANCE.json`` when that file
    is present, and otherwise from the pinned revision used by T008 after
    manifest verification. All three values are checked against the pins.
    Numerical-policy provenance validation is applied to the result.
    """
    import json
    from pathlib import Path

    from routerinterp.instrumentation.geometry import assert_checkpoint_provenance
    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.representations.runtime import bind_verified_checkpoint_provenance

    artifact = Path(artifact_dir)
    manifest = verify_local_checkpoint(artifact)
    pins = load_huginn_pins()
    source = manifest.get("source")
    actual_checkpoint = (
        source.get("checkpoint_id") if isinstance(source, dict) else None
    )
    if not isinstance(actual_checkpoint, str) or not actual_checkpoint:
        raise PreflightError(
            "verified artifact manifest lacks a non-empty source.checkpoint_id"
        )
    actual_manifest = manifest.get("manifest_sha256")
    if not isinstance(actual_manifest, str) or len(actual_manifest) != 64:
        raise PreflightError("verified artifact manifest lacks manifest_sha256")

    meta = dict(load_meta or {})
    loaded_manifest = meta.get("manifest_sha256")
    if loaded_manifest is not None and loaded_manifest != actual_manifest:
        raise PreflightError(
            f"loaded manifest_sha256 {loaded_manifest!r} != "
            f"verified artifact manifest_sha256 {actual_manifest!r}"
        )
    existing_checkpoint = meta.get("checkpoint_id")
    if existing_checkpoint is not None and existing_checkpoint != actual_checkpoint:
        raise PreflightError(
            f"loaded checkpoint_id {existing_checkpoint!r} != "
            f"verified artifact checkpoint_id {actual_checkpoint!r}"
        )
    meta["manifest_sha256"] = actual_manifest
    meta["checkpoint_id"] = actual_checkpoint

    revision_source = "t008_pinned_revision_after_manifest_verification"
    provenance_path = artifact / "PROVENANCE.json"
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if not isinstance(provenance, dict):
            raise PreflightError("PROVENANCE.json must be an object")
        recorded_manifest = provenance.get("manifest_sha256")
        if recorded_manifest != actual_manifest:
            raise PreflightError(
                f"PROVENANCE.json manifest_sha256 {recorded_manifest!r} != "
                f"verified artifact manifest_sha256 {actual_manifest!r}"
            )
        recorded_revision = provenance.get("hub_revision")
        if not isinstance(recorded_revision, str) or not recorded_revision:
            raise PreflightError("PROVENANCE.json lacks a non-empty hub_revision")
        existing_revision = meta.get("hub_revision")
        if existing_revision is not None and existing_revision != recorded_revision:
            raise PreflightError(
                f"loaded hub_revision {existing_revision!r} != "
                f"PROVENANCE.json hub_revision {recorded_revision!r}"
            )
        meta["hub_revision"] = recorded_revision
        revision_source = "artifact_PROVENANCE.json"

    try:
        bound = bind_verified_checkpoint_provenance(meta)
    except Exception as exc:
        raise PreflightError(
            f"checkpoint provenance binding failed: {type(exc).__name__}: {exc}"
        ) from exc

    if bound.get("checkpoint_id") != actual_checkpoint:
        raise PreflightError("bound checkpoint_id differs from the artifact manifest")
    if bound.get("manifest_sha256") != actual_manifest:
        raise PreflightError("bound manifest_sha256 differs from the artifact manifest")
    revision = bound.get("hub_revision")
    if not isinstance(revision, str) or not revision:
        raise PreflightError("bound provenance lacks a non-empty hub_revision")
    if revision != pins.hub_revision:
        raise PreflightError(
            f"hub_revision {revision!r} != pinned {pins.hub_revision!r}"
        )

    checked = assert_checkpoint_provenance(
        bound,
        expected_manifest_sha256=pins.manifest_sha256,
        expected_checkpoint_id=pins.checkpoint_id,
        expected_hub_revision=pins.hub_revision,
    )
    if checked.get("hub_revision") != pins.hub_revision:
        raise PreflightError(
            "numerical-policy provenance lacks the pinned hub_revision"
        )
    bound["provenance_binding"] = {
        "method": "t008_verified_checkpoint_provenance_binding",
        "checkpoint_id_source": "verified_artifact_manifest.source.checkpoint_id",
        "manifest_sha256_source": "verified_artifact_manifest.manifest_sha256",
        "hub_revision_source": revision_source,
        "validated_against_pins": True,
    }
    return bound


def load_verified_path_c_engineering_model(
    model_path: str,
    *,
    device: str | None = None,
) -> PathCEngineeringAdapter:
    """Production Path-C loader — T010/T011 verified checkpoint + locked Path-C."""

    from routerinterp.fidelity.differential_job import load_pretrained_shared_model
    from routerinterp.fidelity.numerical_policy import apply_locked_path_c
    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.representations.t011_r2.t010_reuse import (
        resolve_model_artifact_dir,
    )

    artifact = resolve_model_artifact_dir(model_path)
    verify_local_checkpoint(artifact)
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_pretrained_shared_model(artifact, device=device)
    path_meta = apply_locked_path_c(model)
    meta = bind_path_c_checkpoint_provenance(artifact, meta)
    meta = {**meta, "path_c": path_meta, "artifact_dir": str(artifact)}
    model.load_meta = dict(meta)
    return PathCEngineeringAdapter(model=model, load_meta=meta)


# Two-sided 95% Student-t critical values for degrees of freedom 1 through 30.
STUDENT_T_975 = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.570581835636314,
    6: 2.4469118487916806,
    7: 2.3646242515927844,
    8: 2.306004135204166,
    9: 2.2621571628540993,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    12: 2.1788128296634177,
    13: 2.1603686564610127,
    14: 2.1447866879169273,
    15: 2.131449545559323,
    16: 2.1199052992210112,
    17: 2.1098155778331806,
    18: 2.10092204024096,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    21: 2.079613844727662,
    22: 2.0738730679040147,
    23: 2.0686576104190406,
    24: 2.0638985616280205,
    25: 2.059538552753294,
    26: 2.055529438642871,
    27: 2.0518305164802833,
    28: 2.048407141795244,
    29: 2.045229642132703,
    30: 2.0422724563012373,
}


def student_t_critical(n: int) -> float:
    """Two-sided 95% Student-t critical value for n observations."""
    if n <= 1:
        raise PreflightError("Student-t intervals require at least two observations")
    df = int(n) - 1
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, df=df))
    except ImportError:
        if df in STUDENT_T_975:
            return STUDENT_T_975[df]
        z = 1.959963984540054
        return float(
            z
            + (z**3 + z) / (4 * df)
            + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
        )


def _log_gamma(value: float) -> float:
    import math

    return math.lgamma(value)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function."""
    max_iter = 200
    eps = 3.0e-14
    tiny = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise PreflightError("incomplete-beta continued fraction did not converge")


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    import math

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        _log_gamma(a + b)
        - _log_gamma(a)
        - _log_gamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Two-sided Student-t p-value. Does not require SciPy."""
    if df < 1:
        raise PreflightError("Student-t p-values require positive degrees of freedom")
    try:
        from scipy import stats

        return float(2.0 * stats.t.sf(abs(float(t_stat)), df=int(df)))
    except ImportError:
        x = float(df) / (float(df) + float(t_stat) * float(t_stat))
        tail = _regularized_incomplete_beta(0.5 * float(df), 0.5, x)
        return float(min(1.0, max(0.0, tail)))


def student_t_interval(values: list[float] | np.ndarray) -> dict[str, Any]:
    """Prompt-clustered two-sided 95% Student-t interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n <= 1:
        raise PreflightError("Student-t intervals require at least two observations")
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n))
    critical = student_t_critical(n)
    if se == 0.0:
        p_value = 1.0 if mean == 0.0 else 0.0
    else:
        p_value = student_t_two_sided_p(mean / se, n - 1)
    low, high = mean - critical * se, mean + critical * se
    return {
        "n": n,
        "mean": mean,
        "standard_error": se,
        "critical_value": critical,
        "ci95": [low, high],
        "ci_method": "prompt_clustered_student_t",
        "degrees_of_freedom": n - 1,
        "two_sided_p": p_value,
        "ci_excludes_0": bool(low > 0 or high < 0),
        "values": [float(x) for x in arr],
    }


def paired_prompt_comparison(
    treatment_effects: list[float],
    control_effects_by_prompt: list[list[float]],
) -> dict[str, Any]:
    """Pair each prompt's treatment effect with that prompt's isotropic controls."""
    if len(treatment_effects) != len(control_effects_by_prompt):
        raise PreflightError("paired comparison requires controls for every prompt")
    rows = []
    differences = []
    for index, (treatment, controls) in enumerate(
        zip(treatment_effects, control_effects_by_prompt, strict=True)
    ):
        if not controls:
            raise PreflightError(f"prompt {index} has no isotropic control effects")
        control_mean = float(np.mean(np.asarray(controls, dtype=np.float64)))
        difference = float(treatment) - control_mean
        differences.append(difference)
        rows.append(
            {
                "prompt_index": index,
                "treatment_B_minus_C": float(treatment),
                "isotropic_control_mean_B_minus_C": control_mean,
                "n_controls": len(controls),
                "paired_difference": difference,
            }
        )
    if len(differences) < 2:
        mean = float(np.mean(np.asarray(differences, dtype=np.float64)))
        return {
            "unit": "prompt",
            "comparison": (
                "treatment_B_minus_C_minus_mean_isotropic_control_B_minus_C"
            ),
            "prompts": rows,
            "mean_paired_difference": mean,
            "standard_error": 0.0,
            "critical_value": None,
            "ci95": [None, None],
            "ci_method": "incomplete_prompt_set",
            "degrees_of_freedom": 0,
            "two_sided_p": None,
            "ci_excludes_0": False,
            "n_prompts": len(differences),
        }
    interval = student_t_interval(differences)
    return {
        "unit": "prompt",
        "comparison": "treatment_B_minus_C_minus_mean_isotropic_control_B_minus_C",
        "prompts": rows,
        "mean_paired_difference": interval["mean"],
        "standard_error": interval["standard_error"],
        "critical_value": interval["critical_value"],
        "ci95": interval["ci95"],
        "ci_method": "paired_prompt_student_t",
        "degrees_of_freedom": interval["degrees_of_freedom"],
        "two_sided_p": interval["two_sided_p"],
        "ci_excludes_0": interval["ci_excludes_0"],
        "n_prompts": interval["n"],
    }


def run_p2_engineering_campaign(
    model: EngineeringModel,
    *,
    activations: np.ndarray,
    routed_to_expert: np.ndarray,
    token_batches: list[Any],
    doses: list[float] | None = None,
    n_controls: int = N_ISOTROPIC_CONTROLS_P2F1,
    seed: int = 0,
    enforce_full_grid: bool = True,
    frozen_direction: np.ndarray | None = None,
    prompt_indices: list[int] | None = None,
) -> dict[str, Any]:
    """P2-F1/P2-F2 campaign: all masses from ``run_abcd_pack`` only."""
    acts = np.asarray(activations, dtype=np.float64)
    routed = np.asarray(routed_to_expert)
    if frozen_direction is None:
        direction = expert_targeted_direction(acts, routed)
        direction_source = "recomputed_expert_targeted_direction"
    else:
        direction = np.asarray(frozen_direction, dtype=np.float64).reshape(-1)
        direction_source = "frozen_expert_selection"
    prompt_ids = (
        list(range(len(token_batches)))
        if prompt_indices is None
        else [int(index) for index in prompt_indices]
    )
    if len(prompt_ids) != len(token_batches):
        raise PreflightError("prompt indices do not match the token batches")
    dim = int(direction.shape[0])
    if enforce_full_grid and len(token_batches) < P2F1_MIN_PROMPTS:
        raise PreflightError(
            f"P2-F1 requires ≥{P2F1_MIN_PROMPTS} prompts, got {len(token_batches)}"
        )
    dose_list = (
        list(doses)
        if doses is not None
        else list(np.linspace(0.25, 2.0, P2F1_MIN_DOSES))
    )
    if enforce_full_grid and len(dose_list) < P2F1_MIN_DOSES:
        raise PreflightError(f"P2-F1 requires ≥{P2F1_MIN_DOSES} doses")
    if not dose_list:
        raise PreflightError("P2-F1 requires at least one dose")

    controls = isotropic_controls(dim, n_controls, seed=seed)

    dose_rows = []
    n_packs = 0
    for dose in dose_list:
        prompt_masses = []
        prompt_reinj = []
        prompt_realizations = []
        prompt_survival = []
        prompt_matches = []
        control_effects: list[float] = []
        prompt_archives = []
        control_archives = []
        # Full grid: prompts × (1 treatment + n_controls) per dose → ≥8×3×33 packs
        rejected_realizations = []
        for local_pi, tokens in enumerate(token_batches):
            pi = prompt_ids[local_pi]
            treat = model.run_abcd_pack(
                tokens=tokens,
                direction=direction,
                dose=float(dose),
                prompt_index=pi,
            )
            n_packs += 1
            realized_treat = treat["realized"]
            if not realized_treat.get("accepted_dose"):
                rejected_realizations.append(
                    {
                        "prompt_index": pi,
                        "dose": float(dose),
                        "kind": "treatment",
                        "realized_over_requested": realized_treat.get(
                            "realized_over_requested"
                        ),
                        "directional_cosine": realized_treat.get("directional_cosine"),
                    }
                )
            carried = treat.get("carried_state")
            if carried is None:
                raise PreflightError(
                    f"prompt {pi} did not return its genuine carried state"
                )
            carried_arr = np.asarray(carried, dtype=np.float64).reshape(-1)
            if carried_arr.shape[0] != dim:
                raise PreflightError(
                    f"carried state dim {carried_arr.shape[0]} != direction dim {dim}"
                )
            matched = match_controls_on_realized_norm(
                float(realized_treat["realized_norm"]),
                controls,
                original_state=carried_arr,
            )
            prompt_masses.append(treat["expert_mass"])
            prompt_reinj.append(treat["reinjection_post_norm"])
            prompt_realizations.append(realized_treat)
            prompt_survival.append(treat.get("reinjection") or {})
            prompt_archives.append(
                {
                    "prompt_index": pi,
                    "token_sequence_sha256": hashlib.sha256(
                        json.dumps(
                            [int(x) for x in np.asarray(tokens).reshape(-1)],
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest(),
                    "kind": "treatment",
                    "target_expert": treat.get("target_expert"),
                    "intervention_iteration": treat.get("intervention_iteration"),
                    "realized": realized_treat,
                    "condition_C_realization": treat.get("condition_C_realization"),
                    "routing_reproduction": treat.get("routing_reproduction"),
                    "expert_mass": treat["expert_mass"],
                    "expert_weight_profiles": treat.get("expert_weight_profiles"),
                    "reinjection": treat.get("reinjection"),
                    "conditions": ["A", "B", "C", "D"],
                }
            )
            n_control_matched = 0
            prompt_control_effects = []
            for ci, ctrl in enumerate(controls):
                planned = matched["controls"][ci]
                scale = float(planned.get("scale") or 0.0)
                cpack = model.run_abcd_pack(
                    tokens=tokens,
                    direction=ctrl,
                    dose=scale,
                    prompt_index=pi,
                )
                n_packs += 1
                actual = float(cpack["realized"]["realized_norm"])
                target = float(realized_treat["realized_norm"])
                rel = abs(actual - target) / max(target, 1e-12)
                control_matched = bool(planned.get("matched")) and rel <= float(
                    matched["atol_frac"]
                )
                if not cpack["realized"].get("accepted_dose"):
                    rejected_realizations.append(
                        {
                            "prompt_index": pi,
                            "control_index": ci,
                            "dose": float(dose),
                            "kind": "isotropic_control",
                            "realized_over_requested": cpack["realized"].get(
                                "realized_over_requested"
                            ),
                            "directional_cosine": cpack["realized"].get(
                                "directional_cosine"
                            ),
                        }
                    )
                if control_matched:
                    n_control_matched += 1
                cm = cpack["expert_mass"]
                control_effects.append(float(cm["B"] - cm["C"]))
                prompt_control_effects.append(float(cm["B"] - cm["C"]))
                control_archives.append(
                    {
                        "prompt_index": pi,
                        "token_sequence_sha256": hashlib.sha256(
                            json.dumps(
                                [int(x) for x in np.asarray(tokens).reshape(-1)],
                                separators=(",", ":"),
                            ).encode()
                        ).hexdigest(),
                        "control_index": ci,
                        "kind": "isotropic_control",
                        "target_expert": cpack.get("target_expert"),
                        "intervention_iteration": cpack.get("intervention_iteration"),
                        "requested_scale": scale,
                        "realized_norm_relative_error": rel,
                        "matched_on_realized_norm": control_matched,
                        "condition_C_realization": cpack.get("condition_C_realization"),
                        "routing_reproduction": cpack.get("routing_reproduction"),
                        "realized": cpack["realized"],
                        "expert_mass": cm,
                        "expert_weight_profiles": cpack.get("expert_weight_profiles"),
                        "reinjection": cpack.get("reinjection"),
                        "effect_B_minus_C": float(cm["B"] - cm["C"]),
                        "conditions": ["A", "B", "C", "D"],
                    }
                )
            prompt_matches.append(
                {
                    "prompt_index": pi,
                    "n_controls": len(controls),
                    "n_matched": n_control_matched,
                    "carried_state_norm": float(np.linalg.norm(carried_arr)),
                    "control_effects_B_minus_C": prompt_control_effects,
                }
            )

        realized_ref = {
            key: float(np.mean([r[key] for r in prompt_realizations]))
            for key in (
                "requested_norm",
                "realized_norm",
                "realized_over_requested",
                "directional_cosine",
            )
        }
        realized_ref["accepted_dose"] = all(
            bool(r["accepted_dose"]) for r in prompt_realizations
        )
        realized_ref["backend"] = prompt_realizations[0].get("backend")
        realized_ref["definition"] = prompt_realizations[0].get("definition")

        treat_mass = {
            k: float(np.mean([m[k] for m in prompt_masses]))
            for k in ("A", "B", "C", "D")
        }
        abcd = abcd_comparison_metrics(expert_mass=treat_mass)
        ratios = [
            float(s["survival_ratio"])
            for s in prompt_survival
            if isinstance(s, dict) and "survival_ratio" in s
        ]
        if len(ratios) != len(token_batches):
            raise PreflightError("reinjection survival missing from an executed pack")
        reinj = {
            "ok": True,
            "boundary": "input_injection_before_and_after",
            "survival_ratio": float(np.mean(ratios)),
            "prompt_survival_ratio": ratios,
            "post_reinjection_realized_norm": float(np.mean(prompt_reinj)),
        }
        prompt_effects = [float(m["B"] - m["C"]) for m in prompt_masses]
        pe = np.asarray(prompt_effects, dtype=np.float64)
        mean_e = float(pe.mean())
        se = float(pe.std(ddof=1) / np.sqrt(len(pe))) if len(pe) > 1 else 0.0
        # Incomplete one-prompt chunks are merged before scientific inference.
        critical = student_t_critical(len(pe)) if len(pe) > 1 else 0.0
        ci_low, ci_high = mean_e - critical * se, mean_e + critical * se
        ctrl_arr = np.asarray(control_effects, dtype=np.float64)
        exceeds_controls = (
            mean_e > float(np.percentile(ctrl_arr, 95)) if len(ctrl_arr) else False
        )

        dose_rows.append(
            {
                "dose": float(dose),
                "realized": {
                    k: realized_ref[k]
                    for k in (
                        "requested_norm",
                        "realized_norm",
                        "realized_over_requested",
                        "directional_cosine",
                        "accepted_dose",
                        "backend",
                        "definition",
                    )
                },
                "controls_matched": int(sum(m["n_matched"] for m in prompt_matches)),
                "controls_matched_by_prompt": prompt_matches,
                "prompt_realizations": [
                    {
                        key: r[key]
                        for key in (
                            "requested_norm",
                            "realized_norm",
                            "realized_over_requested",
                            "directional_cosine",
                            "accepted_dose",
                            "backend",
                        )
                    }
                    for r in prompt_realizations
                ],
                "abcd": abcd,
                "reinjection": reinj,
                "prompt_effects_B_minus_C": prompt_effects,
                "prompt_expert_mass": prompt_masses,
                "prompt_reinjection": prompt_survival,
                "control_effects_B_minus_C": control_effects,
                "ci95": [ci_low, ci_high],
                "ci_excludes_0": bool(ci_low > 0 or ci_high < 0),
                "exceeds_isotropic_controls": exceeds_controls,
                "prompt_archive": prompt_archives,
                "control_archive": control_archives,
                "rejected_realizations": rejected_realizations,
                "control_matching_complete": all(
                    match["n_matched"] == match["n_controls"]
                    for match in prompt_matches
                ),
                "paired_prompt_comparison": paired_prompt_comparison(
                    prompt_effects,
                    [match["control_effects_B_minus_C"] for match in prompt_matches],
                ),
            }
        )

    n_forwards = int(getattr(model, "n_condition_forwards", 0))
    if enforce_full_grid and n_packs < MIN_ENGINEERING_PACKS:
        raise PreflightError(
            f"engineering packs {n_packs} < required {MIN_ENGINEERING_PACKS}"
        )
    if enforce_full_grid and n_forwards < MIN_CONDITION_FORWARDS:
        raise PreflightError(
            f"condition forwards {n_forwards} < required {MIN_CONDITION_FORWARDS}"
        )

    return {
        "ok": True,
        "mode": "pretrained_or_instrumented",
        "not_t013_science": True,
        "n_engineering_packs": n_packs,
        "n_condition_forwards": n_forwards,
        "min_packs_required": MIN_ENGINEERING_PACKS,
        "min_condition_forwards_required": MIN_CONDITION_FORWARDS,
        "p2f1": {
            "gate": "P2-F1",
            "n_prompts": len(token_batches),
            "n_doses": len(dose_list),
            "n_isotropic_controls": n_controls,
            "doses": dose_rows,
            "spec": {"not_t013_science": True},
        },
        "p2f2": {
            "gate": "P2-F2",
            "realizations": [r["realized"] for r in dose_rows],
        },
        "measurements_from": "run_abcd_pack",
        "refused_caller_supplied_masses": True,
        "direction_source": direction_source,
        "direction_sha256": hashlib.sha256(
            np.ascontiguousarray(direction, dtype=np.float64).tobytes()
        ).hexdigest(),
    }
