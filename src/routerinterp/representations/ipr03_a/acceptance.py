"""C1–C6 acceptance matrix for the exploratory pilot implementation."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_a.costs import exploratory_cost_estimate
from routerinterp.representations.ipr03_a.packaging import verify_isolated_replica
from routerinterp.representations.ipr03_a.readout import readout_distinctness_report
from routerinterp.representations.ipr03_a.records import historical_record_corrections
from routerinterp.representations.ipr03_a.sampling import select_exploratory_sample
from routerinterp.representations.ipr03_a.spec import (
    CLAMP_ALL_RECURRENT_CORE_LAYERS,
    EXPECTED_DISCOVERY_SD,
    H2_H3_READOUT_ITERATION,
    ISOTROPIC_SENSITIVITY_TVD,
    N_DIRECTIONS,
    N_PROMPTS,
    N_SAMPLE_TOPICS,
    N_SIGNED_PERTURBATIONS,
    PAID_EXECUTION_AUTHORIZED,
    ROUTING_MEASUREMENT_LAYERS,
)


def acceptance_matrix() -> dict[str, Any]:
    sample = select_exploratory_sample()
    readout = readout_distinctness_report()
    cost = exploratory_cost_estimate()
    replica = verify_isolated_replica()
    records = historical_record_corrections()
    rows = [
        {
            "id": "C1",
            "condition": (
                "Preserve 24 validation prompts, 12 topics, 25 directions, both "
                "signs and the locked L2 dose. Separate historical P2-F1 from "
                "confirmatory H1/F-N2 and exploratory control reporting."
            ),
            "implementation": "prelaunch_compliant",
            "scientific_gate": "unexecuted",
            "evidence": {
                "n_prompts": sample["n_prompts"],
                "n_topics": sample["n_sample_topics"],
                "n_directions": N_DIRECTIONS,
                "dose_l2": EXPECTED_DISCOVERY_SD,
                "fn2_lock_unmodified": records["p2f1_versus_h1"]["fn2_lock_unmodified"],
            },
        },
        {
            "id": "C2",
            "condition": (
                "Clamp and replay all recurrent-core MoE layers on "
                "post-intervention iterations. Measure primary H1 routing on "
                "layers 8–10."
            ),
            "implementation": "prelaunch_compliant",
            "scientific_gate": "unexecuted",
            "evidence": {
                "clamp_all_recurrent_core_layers": CLAMP_ALL_RECURRENT_CORE_LAYERS,
                "h1_measurement_layers": list(ROUTING_MEASUREMENT_LAYERS),
            },
        },
        {
            "id": "C3",
            "condition": (
                "Primary H2/H3 readout at end-of-core iteration 2, last story "
                "token, discovery-fitted T011 probe. H2 uses B−C and D−A versus "
                "matched controls; C−A is secondary. Replay fidelity separates "
                "mechanical integrity from scientific correspondence. H3 odd/even "
                "and control-relative feedback are preserved."
            ),
            "implementation": "prelaunch_compliant",
            "scientific_gate": "unexecuted",
            "evidence": {
                "readout_iteration": H2_H3_READOUT_ITERATION,
                "activation_space_cosine_iter2": readout[
                    "activation_space_cosine_iter2"
                ],
            },
        },
        {
            "id": "C4",
            "condition": (
                "Compute and authenticate condition A once per prompt; reuse "
                "baseline state and routing; verify cached-A equivalence, "
                "clamp-to-self and replay-to-self; check all 50 signed "
                "perturbations from cached A; verify packaging through an "
                "isolated replica; require committed provenance and durable "
                "supervision; bind forwards and timeout reservations to $4."
            ),
            "implementation": "prelaunch_compliant",
            "scientific_gate": "unexecuted",
            "evidence": {
                "n_signed_perturbations": N_SIGNED_PERTURBATIONS,
                "replica_ok": replica["ok"],
                "n_forward_equivalents": cost["n_forward_equivalents"],
                "projected_usd_total": cost["projected_usd_total"],
                "sequential_peak_usd": cost["sequential_peak_usd"],
            },
        },
        {
            "id": "C5",
            "condition": (
                "Primary uncertainty is topic-level Student-t. Bootstrap is "
                "sensitivity only. Report draw-level contrasts, family ranges "
                "and draw-level uncertainty. No confirmatory significance or "
                "tail-rank claims. Isotropic sensitivity threshold 0.02 TVD."
            ),
            "implementation": "prelaunch_compliant",
            "scientific_gate": "unexecuted",
            "evidence": {
                "isotropic_sensitivity_tvd": ISOTROPIC_SENSITIVITY_TVD,
                "confirmatory_significance_claimed": False,
            },
        },
        {
            "id": "C6",
            "condition": (
                "Record historical FAIL outcomes, corrected activation-space "
                "probe cosine, conditional recovery history, natural-contrast "
                "reference hashes, dose heterogeneity and desperation-context "
                "limitations. Archive the external review."
            ),
            "implementation": "prelaunch_compliant",
            "scientific_gate": "unexecuted",
            "evidence": {
                "activation_space_cosine_iter0": records[
                    "activation_space_probe_cosine"
                ]["activation_space_cosine_iter0"],
                "natural_contrast_file_sha256": records["natural_contrast_reference"][
                    "file_sha256"
                ],
                "dose_over_desperation_only_sd": records["dose_heterogeneity"][
                    "dose_over_desperation_only_sd"
                ],
            },
        },
    ]
    if sample["n_prompts"] != N_PROMPTS or sample["n_sample_topics"] != N_SAMPLE_TOPICS:
        raise RuntimeError("acceptance sample locks drifted")
    return {
        "ok": True,
        "paid_execution_authorized": PAID_EXECUTION_AUTHORIZED,
        "scientific_execution": "unexecuted",
        "rows": rows,
        "stop": (
            "Implementation complete. Stop for research-lead audit and explicit "
            "owner expenditure authorization."
        ),
    }
