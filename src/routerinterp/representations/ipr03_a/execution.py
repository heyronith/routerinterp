"""A–D execution pathway with cached condition A and identity checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.fidelity import (
    check_signed_perturbations_from_cached_a,
    require_signed_perturbations,
    state_sha256,
)
from routerinterp.representations.ipr03_a.readout import score_independent_readout
from routerinterp.representations.ipr03_a.replay import (
    mechanical_replay_integrity,
    scientific_replay_correspondence,
)
from routerinterp.representations.ipr03_a.routing import (
    clamp_layers_for,
    expert_selection_changes,
    measurement_layers_for,
    require_complete_window,
    routing_profile,
    signed_shift,
    window_tvd,
)
from routerinterp.representations.ipr03_a.spec import (
    CLAMP_MODE,
    H2_H3_READOUT_ITERATION,
    INTERVENTION_ITERATION,
    MEASUREMENT_ITERATION,
    N_SIGNED_PERTURBATIONS,
)


def _token_vector(state: Any, token_position: int) -> Any:
    if state.ndim != 3 or int(state.shape[0]) != 1:
        raise PreflightError("carried state must be a B×L×D tensor with batch size 1")
    if token_position < 0 or token_position >= int(state.shape[1]):
        raise PreflightError("last story token is outside the captured state")
    return state[0, token_position, :].detach()


def _numpy_state(tensor: Any) -> np.ndarray:
    return tensor.detach().float().cpu().numpy().astype(np.float64).reshape(-1)


def _states_equal(left: Any, right: Any) -> bool:
    import torch

    return bool(torch.equal(left, right))


def _routing_equal(left: dict[Any, Any], right: dict[Any, Any]) -> bool:
    import torch

    if set(left) != set(right):
        return False
    for key in left:
        if not torch.equal(left[key].indices, right[key].indices):
            return False
        if not torch.equal(left[key].scores, right[key].scores):
            return False
    return True


def _score_or_fixture(state: np.ndarray, *, fixture: bool, root: Any) -> dict[str, Any]:
    if fixture:
        return {
            "iteration": H2_H3_READOUT_ITERATION,
            "mean_score": float(state.mean()),
            "method": "cpu_fixture_state_mean",
            "orientation": "positive_toward_desperation",
        }
    return score_independent_readout(
        state, iteration=H2_H3_READOUT_ITERATION, root=root
    )


def run_prompt_pack(
    model: Any,
    tokens: Any,
    directions: list[dict[str, Any]],
    *,
    dose: float,
    fixture: bool = False,
    root: Any = None,
    story_token_index: int | None = None,
    max_signed_packs: int | None = None,
) -> dict[str, Any]:
    """Compute A once, verify identities and 50 perturbations, then run B–D."""
    import torch

    from routerinterp.instrumentation.conditions import run_causal_condition
    from routerinterp.instrumentation.hooks import snapshot_routing

    tok = torch.as_tensor(tokens)
    if tok.ndim == 1:
        tok = tok.unsqueeze(0)
    if tok.ndim != 2 or int(tok.shape[0]) != 1:
        raise PreflightError("pilot packs require batch size 1")
    token_pos = int(
        tok.shape[1] - 1 if story_token_index is None else story_token_index
    )
    token_positions = [token_pos]
    clamp_layers = clamp_layers_for(model)
    measure_layers = measurement_layers_for(model)
    n_experts = int(model.cfg.num_experts)
    n_forwards = 0

    def _run(condition: str, **kwargs: Any) -> Any:
        nonlocal n_forwards
        pack = run_causal_condition(
            model,
            tok,
            condition=condition,  # type: ignore[arg-type]
            intervention_iteration=INTERVENTION_ITERATION,
            token_positions=token_positions,
            clamp_layer_ids=clamp_layers,
            allow_cpu_fixture=True,
            **kwargs,
        )
        n_forwards += 1
        return pack

    baseline = _run("A")
    recapture = _run("A")
    pre = (baseline.extras.get("end_of_core_pre_intervention") or {}).get(
        INTERVENTION_ITERATION
    )
    if pre is None:
        raise PreflightError(
            "condition A did not capture the intervention carried state"
        )
    carried = _token_vector(pre, token_pos)
    recapture_pre = (recapture.extras.get("end_of_core_pre_intervention") or {}).get(
        INTERVENTION_ITERATION
    )
    cached_equivalent = bool(
        recapture_pre is not None
        and _states_equal(carried, _token_vector(recapture_pre, token_pos))
        and _routing_equal(baseline.routing, recapture.routing)
        and _states_equal(
            baseline.end_of_core_states[H2_H3_READOUT_ITERATION],
            recapture.end_of_core_states[H2_H3_READOUT_ITERATION],
        )
    )
    if not cached_equivalent:
        raise PreflightError("cached condition-A recapture is not equivalent")

    param = next(model.parameters())
    zero = torch.zeros(
        int(model.cfg.model_dim), device=param.device, dtype=param.dtype
    )
    baseline_routing = snapshot_routing(baseline.routing)
    clamp_self = _run(
        "C",
        representation_delta=zero,
        baseline_routing=baseline_routing,
        clamp_mode=CLAMP_MODE,
    )
    replay_self = _run(
        "D",
        replay_routing=baseline_routing,
        clamp_mode=CLAMP_MODE,
    )
    clamp_self_ok = bool(
        _routing_equal(clamp_self.routing, baseline.routing)
        and _states_equal(
            clamp_self.end_of_core_states[H2_H3_READOUT_ITERATION],
            baseline.end_of_core_states[H2_H3_READOUT_ITERATION],
        )
    )
    replay_self_ok = bool(
        _routing_equal(replay_self.routing, baseline.routing)
        and _states_equal(
            replay_self.end_of_core_states[H2_H3_READOUT_ITERATION],
            baseline.end_of_core_states[H2_H3_READOUT_ITERATION],
        )
    )
    if not clamp_self_ok or not replay_self_ok:
        raise PreflightError("clamp-to-self or replay-to-self identity failed")

    carried_np = _numpy_state(carried)
    fidelity = require_signed_perturbations(
        check_signed_perturbations_from_cached_a(
            carried_np, directions, dose=float(dose)
        )
    )
    if int(fidelity["n_signed_perturbations"]) != N_SIGNED_PERTURBATIONS:
        raise PreflightError("cached A did not evaluate all 50 signed perturbations")

    treatment = next(row for row in directions if row.get("is_treatment"))
    controls = [row for row in directions if not row.get("is_treatment")]
    fidelity_by_key = {
        (item["name"], float(item["sign"])): item for item in fidelity["records"]
    }

    readout_a_state = _numpy_state(
        _token_vector(
            baseline.end_of_core_states[H2_H3_READOUT_ITERATION], token_pos
        )
    )
    _score_or_fixture(readout_a_state, fixture=fixture, root=root)
    profile_a = routing_profile(
        baseline,
        token_position=token_pos,
        layers=measure_layers,
        n_experts=n_experts,
    )
    require_complete_window(profile_a, n_experts=n_experts)

    packs: list[dict[str, Any]] = []
    planned = []
    for row in [treatment, *controls]:
        for sign in (1.0, -1.0):
            planned.append((row, sign))
    if max_signed_packs is not None:
        planned = planned[: int(max_signed_packs)]

    for row, sign in planned:
        meta = fidelity_by_key[(row["name"], float(sign))]
        unit = np.asarray(row["vector"], dtype=np.float64).reshape(-1)
        if row.get("is_treatment"):
            requested_np = sign * float(dose) * unit
        else:
            requested_np = sign * float(meta["scale"]) * unit
        requested = torch.as_tensor(
            requested_np,
            device=carried.device,
            dtype=carried.dtype,
        )
        pack_b = _run("B", representation_delta=requested)
        replay_routing = snapshot_routing(pack_b.routing)
        pack_c = _run(
            "C",
            representation_delta=requested,
            baseline_routing=baseline_routing,
            clamp_mode=CLAMP_MODE,
        )
        pack_d = _run(
            "D",
            replay_routing=replay_routing,
            clamp_mode=CLAMP_MODE,
        )
        profiles = {
            "A": profile_a,
            "B": routing_profile(
                pack_b,
                token_position=token_pos,
                layers=measure_layers,
                n_experts=n_experts,
            ),
            "C": routing_profile(
                pack_c,
                token_position=token_pos,
                layers=measure_layers,
                n_experts=n_experts,
            ),
            "D": routing_profile(
                pack_d,
                token_position=token_pos,
                layers=measure_layers,
                n_experts=n_experts,
            ),
        }
        for profile in profiles.values():
            require_complete_window(profile, n_experts=n_experts)
        states = {
            cond: _numpy_state(
                _token_vector(
                    rec.end_of_core_states[H2_H3_READOUT_ITERATION], token_pos
                )
            )
            for cond, rec in (
                ("A", baseline),
                ("B", pack_b),
                ("C", pack_c),
                ("D", pack_d),
            )
        }
        readouts = {
            cond: _score_or_fixture(states[cond], fixture=fixture, root=root)
            for cond in ("A", "B", "C", "D")
        }
        mechanical = mechanical_replay_integrity(
            profile_a=profiles["A"],
            profile_b=profiles["B"],
            profile_c=profiles["C"],
            profile_d=profiles["D"],
        )
        scientific = scientific_replay_correspondence(
            profile_a=profiles["A"],
            profile_b=profiles["B"],
            profile_d=profiles["D"],
            readout_a=float(readouts["A"]["mean_score"]),
            readout_b=float(readouts["B"]["mean_score"]),
            readout_d=float(readouts["D"]["mean_score"]),
            state_a=states["A"],
            state_b=states["B"],
            state_d=states["D"],
        )
        override_c = list(pack_c.extras.get("overrides_applied_sites") or [])
        override_d = list(pack_d.extras.get("overrides_applied_sites") or [])
        expected_sites = {
            (iteration, layer)
            for iteration in range(
                INTERVENTION_ITERATION + 1, int(model.cfg.loop_times)
            )
            for layer in clamp_layers
        }
        if set(map(tuple, override_c)) != expected_sites:
            raise PreflightError(
                "condition C override sites are not the recurrent core"
            )
        if set(map(tuple, override_d)) != expected_sites:
            raise PreflightError(
                "condition D override sites are not the recurrent core"
            )
        packs.append(
            {
                "direction": row["name"],
                "family": row["family"],
                "sign": sign,
                "is_treatment": bool(row.get("is_treatment")),
                "fidelity": meta,
                "profiles": {key: value.tolist() for key, value in profiles.items()},
                "tvd_vs_A": {
                    cond: window_tvd(profiles["A"], profiles[cond])
                    for cond in ("B", "C", "D")
                },
                "signed_shift_B_minus_A": signed_shift(profiles["A"], profiles["B"]),
                "expert_selection": expert_selection_changes(
                    profiles["A"], profiles["B"]
                ),
                "readout": {
                    cond: float(readouts[cond]["mean_score"])
                    for cond in ("A", "B", "C", "D")
                },
                "readout_iteration": H2_H3_READOUT_ITERATION,
                "mechanical_replay": mechanical,
                "scientific_replay": scientific,
                "override_sites_C": [list(site) for site in override_c],
                "override_sites_D": [list(site) for site in override_d],
                "clamp_layers": clamp_layers,
                "measurement_layers": list(measure_layers),
                "measurement_iteration": MEASUREMENT_ITERATION,
            }
        )

    return {
        "ok": True,
        "n_forwards": n_forwards,
        "cached_A": {
            "state_sha256": state_sha256(carried_np),
            "equivalent_recapture": True,
            "clamp_to_self": True,
            "replay_to_self": True,
        },
        "fidelity": {
            "ok": True,
            "n_signed_perturbations": fidelity["n_signed_perturbations"],
            "state_sha256": fidelity["state_sha256"],
        },
        "clamp_layers": clamp_layers,
        "measurement_layers": list(measure_layers),
        "readout_iteration": H2_H3_READOUT_ITERATION,
        "token_position": token_pos,
        "packs": packs,
        "paid_execution_authorized": False,
    }
