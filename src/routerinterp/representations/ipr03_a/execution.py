"""A–D execution pathway with cached condition A and identity checks."""

from __future__ import annotations

import hashlib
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
    declared_window_keys,
    full_window_mechanical_integrity,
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
    PRODUCTION_LOOP_TIMES,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_MATCH_ATOL_FRAC,
    REALIZED_NORM_RATIO_MIN,
)
from routerinterp.representations.ipr03_r4.engineering_model import (
    realized_from_intervention_tensors,
)


def _unwrap(model: Any) -> tuple[Any, dict[str, Any] | None]:
    if hasattr(model, "model") and hasattr(model, "load_meta"):
        return model.model, dict(model.load_meta)
    return model, getattr(model, "load_meta", None)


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


def _archive_gpu_realization(
    record: Any,
    *,
    token_position: int,
    requested: np.ndarray,
    require_accepted: bool,
) -> dict[str, Any]:
    meta = record.extras.get("intervention_meta") or {}
    pre = meta.get("pre_intervention_state")
    post = meta.get("post_intervention_state")
    if pre is None or post is None:
        raise PreflightError("intervention metadata lacks pre/post tensors")
    realized = realized_from_intervention_tensors(
        _token_vector(pre, token_position),
        _token_vector(post, token_position),
        requested,
    )
    vector = np.asarray(realized["realized_vector"], dtype=np.float64)
    realized["realized_sha256"] = hashlib.sha256(
        np.ascontiguousarray(vector).tobytes()
    ).hexdigest()
    realized["requested_sha256"] = hashlib.sha256(
        np.ascontiguousarray(np.asarray(requested, dtype=np.float64)).tobytes()
    ).hexdigest()
    if require_accepted and not bool(realized.get("accepted_dose")):
        raise PreflightError("GPU-realized perturbation failed P2-F2 thresholds")
    if require_accepted and (
        float(realized["directional_cosine"]) < REALIZED_COSINE_MIN
        or float(realized["realized_over_requested"]) < REALIZED_NORM_RATIO_MIN
    ):
        raise PreflightError("GPU-realized perturbation is below locked thresholds")
    return realized


def _require_tokens_per_expert(
    routing: dict[Any, Any],
    *,
    keys: list[tuple[str, int, int]],
    n_experts: int,
) -> None:
    import torch

    from routerinterp.instrumentation.routing_override import (
        recompute_tokens_per_expert,
    )

    for key in keys:
        if key not in routing:
            raise PreflightError("declared clamp/replay site is missing from routing")
        trace = routing[key]
        recomputed = recompute_tokens_per_expert(trace.indices, n_experts)
        observed = trace.tokens_per_expert.to(dtype=recomputed.dtype)
        if not torch.equal(observed.cpu(), recomputed.cpu()):
            raise PreflightError(
                "tokens_per_expert was not recomputed after clamp or replay"
            )


def _place_tokens(huginn: Any, tokens: Any) -> Any:
    import torch

    device = next(huginn.parameters()).device
    tok = torch.as_tensor(tokens, dtype=torch.long, device=device)
    if tok.ndim == 1:
        tok = tok.unsqueeze(0)
    if tok.ndim != 2 or int(tok.shape[0]) != 1:
        raise PreflightError("pilot packs require batch size 1")
    if tok.device != device:
        raise PreflightError(
            f"token device {tok.device} != model device {device}"
        )
    return tok


def _require_identical_bc_perturbations(
    gpu_b: dict[str, Any],
    gpu_c: dict[str, Any],
    requested: np.ndarray,
) -> dict[str, Any]:
    requested_sha = hashlib.sha256(
        np.ascontiguousarray(np.asarray(requested, dtype=np.float64)).tobytes()
    ).hexdigest()
    left = np.asarray(gpu_b["realized_vector"], dtype=np.float64)
    right = np.asarray(gpu_c["realized_vector"], dtype=np.float64)
    if gpu_b.get("requested_sha256") != requested_sha:
        raise PreflightError("condition B requested perturbation hash mismatch")
    if gpu_c.get("requested_sha256") != requested_sha:
        raise PreflightError("condition C requested perturbation hash mismatch")
    if not np.array_equal(left, right):
        raise PreflightError("B and C treatment perturbations are not identical")
    if gpu_b.get("realized_sha256") != gpu_c.get("realized_sha256"):
        raise PreflightError("B and C realized perturbation hashes differ")
    return {
        "ok": True,
        "identical_B_C": True,
        "requested_sha256": requested_sha,
        "realized_sha256": gpu_b["realized_sha256"],
        "realized_norm_B": float(gpu_b["realized_norm"]),
        "realized_norm_C": float(gpu_c["realized_norm"]),
    }


def verify_gpu_realized_norm_matching(
    packs: list[dict[str, Any]],
    *,
    require: bool,
    atol_frac: float = REALIZED_NORM_MATCH_ATOL_FRAC,
) -> dict[str, Any]:
    by_sign: dict[str, Any] = {}
    for sign in (1.0, -1.0):
        treatments = [
            pack
            for pack in packs
            if pack.get("is_treatment") and float(pack["sign"]) == sign
        ]
        controls = [
            pack
            for pack in packs
            if (not pack.get("is_treatment")) and float(pack["sign"]) == sign
        ]
        if not treatments or not controls:
            by_sign[str(int(sign))] = {
                "ok": False,
                "skipped": True,
                "reason": "incomplete signed packs",
            }
            continue
        treatment = treatments[0]
        matched_controls = []
        sign_ok = True
        for condition in ("B", "C"):
            treatment_norm = float(
                treatment[f"gpu_realized_{condition}"]["realized_norm"]
            )
            rows = []
            condition_ok = True
            for control in controls:
                control_norm = float(
                    control[f"gpu_realized_{condition}"]["realized_norm"]
                )
                rel = abs(control_norm - treatment_norm) / max(treatment_norm, 1e-12)
                matched = rel <= float(atol_frac)
                condition_ok = condition_ok and matched
                rows.append(
                    {
                        "direction": control["direction"],
                        "family": control["family"],
                        "condition": condition,
                        "treatment_realized_norm": treatment_norm,
                        "control_realized_norm": control_norm,
                        "rel_norm_error": rel,
                        "matched": matched,
                    }
                )
            sign_ok = sign_ok and condition_ok
            matched_controls.extend(rows)
        by_sign[str(int(sign))] = {
            "ok": sign_ok,
            "skipped": False,
            "n_controls": len(controls),
            "n_matched_rows": sum(1 for row in matched_controls if row["matched"]),
            "n_rows": len(matched_controls),
            "controls": matched_controls,
        }
    complete = all(not item.get("skipped") for item in by_sign.values())
    ok = complete and all(item.get("ok") for item in by_sign.values())
    if require and not ok:
        raise PreflightError(
            "GPU-realized control norms are not matched to GPU-realized "
            "treatment norms"
        )
    return {
        "ok": ok,
        "complete": complete,
        "atol_frac": float(atol_frac),
        "matching_source": "gpu_realized_pre_post_tensors",
        "by_sign": by_sign,
        "positive_and_negative_matched_separately": True,
    }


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

    with torch.inference_mode():
        if not torch.is_inference_mode_enabled():
            raise PreflightError("pilot pack execution requires torch.inference_mode")
        return _run_prompt_pack_inference(
            model,
            tokens,
            directions,
            dose=dose,
            fixture=fixture,
            root=root,
            story_token_index=story_token_index,
            max_signed_packs=max_signed_packs,
        )


def _run_prompt_pack_inference(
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
    import torch

    from routerinterp.instrumentation.conditions import run_causal_condition
    from routerinterp.instrumentation.geometry import is_cpu_fixture_model
    from routerinterp.instrumentation.hooks import snapshot_routing

    huginn, load_meta = _unwrap(model)
    if not fixture:
        if is_cpu_fixture_model(huginn):
            raise PreflightError(
                "production pathway refuses a CPU fixture as the Path-C model"
            )
        if int(huginn.cfg.loop_times) != PRODUCTION_LOOP_TIMES:
            raise PreflightError("production recurrent depth is not the locked 8")
    tok = _place_tokens(huginn, tokens)
    token_pos = int(
        tok.shape[1] - 1 if story_token_index is None else story_token_index
    )
    token_positions = [token_pos]
    clamp_layers = clamp_layers_for(huginn)
    measure_layers = measurement_layers_for(huginn)
    n_experts = int(huginn.cfg.num_experts)
    n_forwards = 0
    loop_times = int(huginn.cfg.loop_times)
    window_keys = declared_window_keys(
        intervention_iteration=INTERVENTION_ITERATION,
        loop_times=loop_times,
        clamp_layers=clamp_layers,
    )

    def _run(condition: str, **kwargs: Any) -> Any:
        nonlocal n_forwards
        pack = run_causal_condition(
            huginn,
            tok,
            condition=condition,  # type: ignore[arg-type]
            intervention_iteration=INTERVENTION_ITERATION,
            token_positions=token_positions,
            clamp_layer_ids=clamp_layers,
            allow_cpu_fixture=bool(fixture),
            load_meta=load_meta,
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

    param = next(huginn.parameters())
    zero = torch.zeros(
        int(huginn.cfg.model_dim), device=param.device, dtype=param.dtype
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
    _require_tokens_per_expert(
        clamp_self.routing, keys=window_keys, n_experts=n_experts
    )
    _require_tokens_per_expert(
        replay_self.routing, keys=window_keys, n_experts=n_experts
    )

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
        window_integrity = full_window_mechanical_integrity(
            observed_c=pack_c.routing,
            source_a=baseline.routing,
            observed_d=pack_d.routing,
            source_b=pack_b.routing,
            intervention_iteration=INTERVENTION_ITERATION,
            loop_times=loop_times,
            clamp_layers=clamp_layers,
        )
        _require_tokens_per_expert(
            pack_c.routing, keys=window_keys, n_experts=n_experts
        )
        _require_tokens_per_expert(
            pack_d.routing, keys=window_keys, n_experts=n_experts
        )
        measurement_integrity = mechanical_replay_integrity(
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
        gpu_b = _archive_gpu_realization(
            pack_b,
            token_position=token_pos,
            requested=requested_np,
            require_accepted=not fixture,
        )
        gpu_c = _archive_gpu_realization(
            pack_c,
            token_position=token_pos,
            requested=requested_np,
            require_accepted=not fixture,
        )
        identical_bc = _require_identical_bc_perturbations(
            gpu_b, gpu_c, requested_np
        )
        override_c = list(pack_c.extras.get("overrides_applied_sites") or [])
        override_d = list(pack_d.extras.get("overrides_applied_sites") or [])
        expected_sites = {
            (iteration, layer)
            for iteration in range(INTERVENTION_ITERATION + 1, loop_times)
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
                "readout_method": readouts["A"]["method"],
                "readout_iteration": H2_H3_READOUT_ITERATION,
                "mechanical_replay": {
                    **window_integrity,
                    "measurement_window": measurement_integrity,
                },
                "scientific_replay": scientific,
                "gpu_realized_B": gpu_b,
                "gpu_realized_C": gpu_c,
                "identical_B_C_perturbation": identical_bc,
                "override_sites_C": [list(site) for site in override_c],
                "override_sites_D": [list(site) for site in override_d],
                "clamp_layers": clamp_layers,
                "measurement_layers": list(measure_layers),
                "measurement_iteration": MEASUREMENT_ITERATION,
            }
        )

    expected_forwards = 4 + 3 * len(planned)
    if n_forwards != expected_forwards:
        raise PreflightError(
            f"prompt pack executed {n_forwards} forwards, expected {expected_forwards}"
        )
    gpu_matching = verify_gpu_realized_norm_matching(
        packs,
        require=max_signed_packs is None,
    )
    return {
        "ok": True,
        "n_forwards": n_forwards,
        "loop_times": loop_times,
        "inference_mode": True,
        "tokens_placed_on_model_device": True,
        "token_device": str(tok.device),
        "model_device": str(next(huginn.parameters()).device),
        "gpu_realized_norm_matching": gpu_matching,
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
            "positive_and_negative_matched_separately": True,
            "records": fidelity["records"],
        },
        "clamp_layers": clamp_layers,
        "measurement_layers": list(measure_layers),
        "readout_iteration": H2_H3_READOUT_ITERATION,
        "token_position": token_pos,
        "pretrained": not fixture,
        "packs": packs,
        "paid_execution_authorized": False,
    }
