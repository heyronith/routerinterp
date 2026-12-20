"""Instrumented engineering models for P2-F1 / P2-F2.

Production uses Path-C + T007 ``run_causal_condition``. CI uses a tiny
torch fixture that still derives A–D masses from executed forwards — never
from caller-supplied constants.
"""

from __future__ import annotations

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
    ) -> dict[str, Any]:
        import torch

        d = np.asarray(direction, dtype=np.float64).reshape(-1)
        if d.shape[0] != self.dim:
            raise PreflightError(f"direction dim {d.shape[0]} != model dim {self.dim}")
        # Carried state from a real forward
        state = self(tokens)
        original = state.detach().float()
        requested = torch.as_tensor(d * float(dose), dtype=torch.float32)
        realized = realized_bf16_perturbation(original, requested)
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
            "n_condition_forwards_in_pack": ABCD_CONDITIONS_PER_PACK,
            "source": "instrumented_torch_fixture_forwards",
        }


@dataclass
class PathCEngineeringAdapter:
    """Production adapter: Path-C Huginn + T007 causal conditions."""

    model: Any
    load_meta: dict[str, Any]
    n_condition_forwards: int = 0
    clamp_layers: tuple[int, ...] = (8, 9, 10)
    intervention_iteration: int = 0

    @property
    def cfg(self) -> Any:
        return self.model.cfg

    def parameters(self):
        return self.model.parameters()

    def run_abcd_pack(
        self,
        *,
        tokens: Any,
        direction: np.ndarray,
        dose: float,
        prompt_index: int,
    ) -> dict[str, Any]:
        import torch

        from routerinterp.instrumentation.conditions import run_causal_condition
        from routerinterp.instrumentation.hooks import snapshot_routing

        del prompt_index
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        tok = torch.as_tensor(tokens, device=device)
        if tok.ndim == 1:
            tok = tok.unsqueeze(0)
        delta = torch.as_tensor(direction * float(dose), device=device, dtype=dtype)

        # Capture carried state for P2-F2 (end-of-core before intervention)
        pack_probe = run_causal_condition(
            self.model,
            tok,
            condition="A",
            intervention_iteration=self.intervention_iteration,
            allow_cpu_fixture=False,
            load_meta=self.load_meta,
        )
        self.n_condition_forwards += 1
        eoc_key = max(pack_probe.end_of_core_states)
        original = pack_probe.end_of_core_states[eoc_key].detach().float().reshape(-1)
        # Truncate/pad to direction dim
        d = np.asarray(direction, dtype=np.float64).reshape(-1)
        if original.numel() < d.shape[0]:
            pad = torch.zeros(d.shape[0] - original.numel())
            original_v = torch.cat([original.cpu(), pad], dim=0)
        else:
            original_v = original.cpu()[: d.shape[0]]
        realized = realized_bf16_perturbation(original_v, d * float(dose))

        packs = {}
        baseline_routing = None
        replay_routing = None
        for cond in ("A", "B", "C", "D"):
            kwargs: dict[str, Any] = {
                "condition": cond,
                "intervention_iteration": self.intervention_iteration,
                "allow_cpu_fixture": False,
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
            if cond == "A":
                baseline_routing = snapshot_routing(pack.routing)
                # A already counted via probe; avoid double-count confusion:
                # probe was separate; this A is the pack A.
            if cond == "B":
                replay_routing = snapshot_routing(pack.routing)
            packs[cond] = pack

        def _expert0_mass(pack: Any) -> float:
            masses = []
            for key, trace in pack.routing.items():
                it, layer = key[0], key[1]
                if it != self.intervention_iteration + 1:
                    continue
                if int(layer) not in self.clamp_layers:
                    continue
                # weight on expert 0 if selected
                idx = trace.indices.detach().float().cpu().numpy().reshape(-1)
                scores = trace.scores.detach().float().cpu().numpy().reshape(-1)
                for i, s in zip(idx, scores, strict=False):
                    if int(i) == 0:
                        masses.append(float(s))
            return float(np.mean(masses)) if masses else 0.0

        expert_mass = {c: _expert0_mass(packs[c]) for c in ("A", "B", "C", "D")}
        # Reinjection: norm of end-of-core delta after next injection boundary
        post = packs["B"].end_of_core_states[eoc_key].detach().float().reshape(-1)
        pre = original
        n = min(post.numel(), pre.numel())
        post_norm = float(torch.linalg.vector_norm(post[:n] - pre[:n]).item())

        return {
            "expert_mass": expert_mass,
            "reinjection_post_norm": post_norm,
            "realized": realized,
            "n_condition_forwards_in_pack": ABCD_CONDITIONS_PER_PACK + 1,  # +probe
            "source": "path_c_run_causal_condition",
        }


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
    meta = {**meta, "path_c": path_meta, "artifact_dir": str(artifact)}
    return PathCEngineeringAdapter(model=model, load_meta=meta)


def run_p2_engineering_campaign(
    model: EngineeringModel,
    *,
    activations: np.ndarray,
    routed_to_expert: np.ndarray,
    token_batches: list[Any],
    doses: list[float] | None = None,
    n_controls: int = N_ISOTROPIC_CONTROLS_P2F1,
    seed: int = 0,
) -> dict[str, Any]:
    """P2-F1/P2-F2 campaign: all masses from ``run_abcd_pack`` only."""
    acts = np.asarray(activations, dtype=np.float64)
    routed = np.asarray(routed_to_expert)
    direction = expert_targeted_direction(acts, routed)
    dim = int(direction.shape[0])
    if len(token_batches) < P2F1_MIN_PROMPTS:
        raise PreflightError(
            f"P2-F1 requires ≥{P2F1_MIN_PROMPTS} prompts, got {len(token_batches)}"
        )
    dose_list = (
        list(doses)
        if doses is not None
        else list(np.linspace(0.25, 2.0, P2F1_MIN_DOSES))
    )
    if len(dose_list) < P2F1_MIN_DOSES:
        raise PreflightError(f"P2-F1 requires ≥{P2F1_MIN_DOSES} doses")

    controls = isotropic_controls(dim, n_controls, seed=seed)
    p0 = next(model.parameters())
    if hasattr(p0, "detach"):
        original_state = p0.detach().float().cpu().numpy().reshape(-1)[:dim]
        if original_state.size < dim:
            original_state = np.pad(original_state, (0, dim - original_state.size))
    else:
        original_state = np.ones(dim)

    dose_rows = []
    n_packs = 0
    for dose in dose_list:
        # Probe realization once per dose on first prompt state
        probe = model.run_abcd_pack(
            tokens=token_batches[0],
            direction=direction,
            dose=float(dose),
            prompt_index=0,
        )
        n_packs += 1
        realized_ref = probe["realized"]
        matched = match_controls_on_realized_norm(
            float(realized_ref["realized_norm"]),
            controls,
            original_state=original_state,
        )

        prompt_masses = []
        prompt_reinj = []
        control_effects: list[float] = []
        # Full grid: prompts × (1 treatment + n_controls) per dose → ≥8×3×33 packs
        for pi, tokens in enumerate(token_batches):
            treat = model.run_abcd_pack(
                tokens=tokens,
                direction=direction,
                dose=float(dose),
                prompt_index=pi,
            )
            n_packs += 1
            prompt_masses.append(treat["expert_mass"])
            prompt_reinj.append(treat["reinjection_post_norm"])
            for ci, ctrl in enumerate(controls):
                scale = float(matched["controls"][ci].get("scale") or float(dose))
                cpack = model.run_abcd_pack(
                    tokens=tokens,
                    direction=ctrl,
                    dose=scale,
                    prompt_index=pi,
                )
                n_packs += 1
                cm = cpack["expert_mass"]
                control_effects.append(float(cm["B"] - cm["C"]))

        treat_mass = {
            k: float(np.mean([m[k] for m in prompt_masses]))
            for k in ("A", "B", "C", "D")
        }
        abcd = abcd_comparison_metrics(expert_mass=treat_mass)
        reinj = reinjection_survival(
            float(realized_ref["realized_norm"]),
            float(np.mean(prompt_reinj)),
        )
        prompt_effects = [float(m["B"] - m["C"]) for m in prompt_masses]
        pe = np.asarray(prompt_effects, dtype=np.float64)
        mean_e = float(pe.mean())
        se = float(pe.std(ddof=1) / np.sqrt(len(pe))) if len(pe) > 1 else 0.0
        ci_low, ci_high = mean_e - 1.96 * se, mean_e + 1.96 * se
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
                "controls_matched": matched["n_matched"],
                "abcd": abcd,
                "reinjection": reinj,
                "prompt_effects_B_minus_C": prompt_effects,
                "control_effects_B_minus_C": control_effects,
                "ci95": [ci_low, ci_high],
                "ci_excludes_0": bool(ci_low > 0 or ci_high < 0),
                "exceeds_isotropic_controls": exceeds_controls,
            }
        )

    n_forwards = int(getattr(model, "n_condition_forwards", 0))
    if n_packs < MIN_ENGINEERING_PACKS:
        raise PreflightError(
            f"engineering packs {n_packs} < required {MIN_ENGINEERING_PACKS}"
        )
    if n_forwards < MIN_CONDITION_FORWARDS:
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
    }
