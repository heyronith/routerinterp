"""Raw-data schema for the exploratory causal pilot."""

from __future__ import annotations

from typing import Any

RAW_DATA_SCHEMA: dict[str, Any] = {
    "schema_id": "ipr03_a_exploratory_pilot_raw_v1",
    "unit": "prompt_direction_sign_pack",
    "required_provenance": [
        "git_commit_sha",
        "model_revision",
        "dataset_hash",
        "configuration",
        "random_seeds",
        "run_id",
        "logs",
        "artifact_paths_and_hashes",
        "measured_costs",
    ],
    "prompt_record": {
        "record_id": "str",
        "topic": "str",
        "text_sha256": "str",
        "cached_A": {
            "state_sha256": "str",
            "equivalent_recapture": "bool",
            "clamp_to_self": "bool",
            "replay_to_self": "bool",
        },
        "fidelity": {
            "n_signed_perturbations": 50,
            "records": "list of 50 signed perturbation rows",
        },
    },
    "pack_record": {
        "direction": "str",
        "family": "str",
        "sign": "+1 or -1",
        "profiles": "A/B/C/D layer-by-expert weights on the H1 window",
        "tvd_vs_A": "B/C/D window TVD versus cached A",
        "readout": "iteration-2 last-token scores for A/B/C/D",
        "mechanical_replay": (
            "full declared recurrent-core window: C==A and D==B at every "
            "post-intervention site"
        ),
        "scientific_replay": "D-A versus B-A correspondence",
        "gpu_realized_B": "actual BF16 pre/post intervention tensors",
        "gpu_realized_C": "actual BF16 pre/post intervention tensors",
        "identical_B_C_perturbation": "B and C apply the same treatment delta",
        "gpu_realized_norm_matching": (
            "control GPU-realized norms matched to treatment GPU-realized norms"
        ),
        "readout_method": "t011_l2_logistic_regression",
        "override_sites_C": "post-intervention recurrent-core sites",
        "override_sites_D": "post-intervention recurrent-core sites",
        "measurement_layers": [8, 9, 10],
        "clamp_layers": "all recurrent-core MoE layers",
    },
    "analysis_outputs": {
        "primary_uncertainty": "topic-level Student-t 95% intervals",
        "bootstrap": "sensitivity only",
        "draw_level_contrasts": True,
        "h1_natural_correspondence": True,
        "h1_family_control_relative_tvd": True,
        "h1_family_natural_correspondence": True,
        "h2_family_specific": True,
        "h3_family_specific": True,
        "h2_outcome": "iteration_2_independent_readout",
        "isotropic_sensitivity_tvd": 0.02,
        "confirmatory_significance_claimed": False,
        "tail_rank_claimed": False,
    },
    "forbidden": [
        "sealed-test rows",
        "fabricated outcomes",
        "confirmatory H1/F-N2 PASS language",
    ],
}


def raw_data_schema() -> dict[str, Any]:
    return dict(RAW_DATA_SCHEMA)
