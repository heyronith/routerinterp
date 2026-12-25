"""Authenticate archived exploratory evidence and synthesize T017 results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.analysis import analyze_prompt_packs
from routerinterp.representations.ipr03_a.closeout import collect_retrieved_prompts
from routerinterp.representations.ipr03_a.identity import recovery_invocations
from routerinterp.representations.ipr03_a.sampling import select_exploratory_sample
from routerinterp.representations.ipr03_a.spec import (
    N_PROMPTS,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
    RECOVERY_OUTPUT_DIR,
    SAMPLE_RECORD_IDS_SHA256,
    SEALED_TEST_ACCESSED,
)
from routerinterp.representations.ipr03_a.stats import (
    aggregate_topic_contrast,
    topic_student_t_interval,
)
from routerinterp.representations.t017.figures import (
    forest_intervals,
    grouped_bars,
    topic_means_plot,
)

BASELINE = "e5e75f65b8c37c172dd41c7888181d6042a01d58"
CONTROL_FAMILIES = (
    "isotropic",
    "covariance_shaped_discovery_only",
    "lexical_control_desperation",
    "lexical_control_relaxation",
    "non_affective_semantic",
    "discriminant",
)
REGISTERED_INTERVAL_KEYS = (
    "h1_treatment_tvd",
    "h2_B_minus_C",
    "h2_D_minus_A",
    "h2_C_minus_A_secondary",
    "h3_odd_control_relative",
    "h3_even_control_relative",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PreflightError(f"{path} is not a JSON object")
    return payload


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _primary(block: dict[str, Any]) -> dict[str, Any]:
    return dict(block["primary"])


def _realized_ok(record: dict[str, Any]) -> bool:
    return (
        record.get("ok") is True
        and float(record["directional_cosine"]) >= REALIZED_COSINE_MIN
        and float(record["realized_over_requested"]) >= REALIZED_NORM_RATIO_MIN
    )


def authenticate_invocation_hashes(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    recovery = base / RECOVERY_OUTPUT_DIR
    reports = []
    for row in recovery_invocations():
        invocation_id = str(row["invocation_id"])
        retrieved = recovery / invocation_id / "retrieved" / invocation_id
        if invocation_id.endswith("gpu_0000"):
            hash_path = recovery / "scientific_artifact_hashes.json"
        else:
            hash_path = recovery / invocation_id / "scientific_artifact_hashes.json"
        recorded = _load(hash_path)
        verified = []
        for relative, meta in recorded.items():
            path = retrieved / relative
            if not path.is_file():
                raise PreflightError(
                    f"missing archived artifact: {invocation_id}/{relative}"
                )
            digest = _sha256(path)
            size = path.stat().st_size
            if digest != meta["sha256"] or size != int(meta["bytes"]):
                raise PreflightError(
                    f"artifact hash mismatch: {invocation_id}/{relative}"
                )
            verified.append(relative)
        evidence = _load(retrieved / "evidence_hashes.json")
        for relative, digest in evidence.items():
            path = retrieved / relative
            if _sha256(path) != digest:
                raise PreflightError(
                    f"worker evidence hash mismatch: {invocation_id}/{relative}"
                )
        result = _load(retrieved / "result.json")
        raw = _load(retrieved / "raw_measurements.json")
        if result.get("ok") is not True or int(result.get("n_forwards") or 0) != 616:
            raise PreflightError(
                f"{invocation_id} is not a completed 616-forward run"
            )
        if int(raw.get("n_prompts") or 0) != 4:
            raise PreflightError(f"{invocation_id} does not archive 4 prompts")
        if result.get("sealed_test_accessed") or result.get("t013_started"):
            raise PreflightError(
                f"{invocation_id} violated sealed-test or T013 locks"
            )
        reports.append(
            {
                "invocation_id": invocation_id,
                "n_verified_files": len(verified),
                "n_worker_evidence_hashes": len(evidence),
                "git_commit_sha": result.get("git_commit_sha"),
                "hash_manifest": str(hash_path.relative_to(base)),
                "hashes_match": True,
            }
        )
    return {"ok": True, "n_invocations": len(reports), "invocations": reports}


def verify_sample_membership(
    prompts: list[dict[str, Any]],
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    sample = select_exploratory_sample(root)
    observed = [str(row["record_id"]) for row in prompts]
    expected = list(sample["record_ids"])
    if sorted(observed) != sorted(expected):
        raise PreflightError("archived prompt ids do not match the locked sample")
    if sample["record_ids_sha256"] != SAMPLE_RECORD_IDS_SHA256:
        raise PreflightError("sample record-id hash differs from the pin")
    topics = sorted({str(row["topic"]) for row in prompts})
    if len(prompts) != N_PROMPTS or len(topics) != 12:
        raise PreflightError("archived sample is not 24 prompts across 12 topics")
    if any(str(row["record_id"]).startswith("ep-test-") for row in prompts):
        raise PreflightError("sealed-test record id present in archived prompts")
    return {
        "ok": True,
        "n_prompts": len(prompts),
        "n_topics": len(topics),
        "record_ids_sha256": sample["record_ids_sha256"],
        "selected_topics": sample["selected_topics"],
        "partition": "validation",
        "sealed_test_accessed": False,
    }


def verify_numerical_and_mechanical_integrity(
    prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    n_packs = 0
    min_cosine_b = 1.0
    min_cosine_c = 1.0
    min_ratio_b = 1.0
    min_ratio_c = 1.0
    max_ratio_b = 0.0
    max_ratio_c = 0.0
    mechanical_ok = 0
    identical_ok = 0
    fidelity_ok = 0
    realized_b_ok = 0
    realized_c_ok = 0
    clamp_c = 0
    replay_d = 0
    tvd_c_zero = 0
    tvd_d_equals_b = 0
    cached_ok = 0
    for prompt in prompts:
        cached = prompt.get("cached_A") or {}
        if (
            cached.get("clamp_to_self") is True
            and cached.get("equivalent_recapture") is True
            and cached.get("replay_to_self") is True
        ):
            cached_ok += 1
        prompt_fidelity = prompt.get("fidelity") or {}
        if prompt_fidelity.get("ok") is not True:
            raise PreflightError(
                f"prompt fidelity failed: {prompt.get('record_id')}"
            )
        matching = prompt.get("gpu_realized_norm_matching") or {}
        if matching.get("ok") is not True or matching.get("complete") is not True:
            raise PreflightError(
                f"realized-norm matching failed: {prompt.get('record_id')}"
            )
        for pack in prompt["packs"]:
            n_packs += 1
            realized_b = pack["gpu_realized_B"]
            realized_c = pack["gpu_realized_C"]
            cosine_b = float(realized_b["directional_cosine"])
            cosine_c = float(realized_c["directional_cosine"])
            ratio_b = float(realized_b["realized_over_requested"])
            ratio_c = float(realized_c["realized_over_requested"])
            min_cosine_b = min(min_cosine_b, cosine_b)
            min_cosine_c = min(min_cosine_c, cosine_c)
            min_ratio_b = min(min_ratio_b, ratio_b)
            min_ratio_c = min(min_ratio_c, ratio_c)
            max_ratio_b = max(max_ratio_b, ratio_b)
            max_ratio_c = max(max_ratio_c, ratio_c)
            if pack["fidelity"].get("accepted") is True:
                fidelity_ok += 1
            if _realized_ok(realized_b):
                realized_b_ok += 1
            if _realized_ok(realized_c):
                realized_c_ok += 1
            mechanical = pack["mechanical_replay"]
            if mechanical.get("ok") is True:
                mechanical_ok += 1
            if mechanical.get("condition_C_matches_condition_A") is True:
                clamp_c += 1
            if mechanical.get("condition_D_matches_condition_B") is True:
                replay_d += 1
            if pack["identical_B_C_perturbation"].get("ok") is True:
                identical_ok += 1
            if float(pack["tvd_vs_A"]["C"]) == 0.0:
                tvd_c_zero += 1
            if float(pack["tvd_vs_A"]["D"]) == float(pack["tvd_vs_A"]["B"]):
                tvd_d_equals_b += 1
    if n_packs != N_PROMPTS * 50:
        raise PreflightError("archived pack count is not 24 x 50")
    checks = {
        "fidelity_ok": fidelity_ok,
        "realized_B_ok": realized_b_ok,
        "realized_C_ok": realized_c_ok,
        "mechanical_ok": mechanical_ok,
        "identical_B_C": identical_ok,
        "clamp_C_matches_A": clamp_c,
        "replay_D_matches_B": replay_d,
        "tvd_C_is_zero": tvd_c_zero,
        "tvd_D_equals_B": tvd_d_equals_b,
    }
    if any(value != n_packs for value in checks.values()):
        raise PreflightError(
            f"mechanical or numerical integrity failed: {checks}"
        )
    if cached_ok != N_PROMPTS:
        raise PreflightError("cached-A self-checks failed")
    return {
        "ok": True,
        "n_prompts": N_PROMPTS,
        "n_packs": n_packs,
        "realized_B_cosine_min_observed": min_cosine_b,
        "realized_C_cosine_min_observed": min_cosine_c,
        "realized_B_norm_ratio_min_observed": min_ratio_b,
        "realized_C_norm_ratio_min_observed": min_ratio_c,
        "realized_B_norm_ratio_max_observed": max_ratio_b,
        "realized_C_norm_ratio_max_observed": max_ratio_c,
        "registered_cosine_min": REALIZED_COSINE_MIN,
        "registered_norm_ratio_min": REALIZED_NORM_RATIO_MIN,
        "cached_A_self_checks": cached_ok,
        **checks,
        "mechanical_integrity_is_not_scientific_replay": True,
    }


def reproduce_registered_estimands(
    prompts: list[dict[str, Any]],
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    reproduced = analyze_prompt_packs(prompts, root=root)
    archived = _load(
        Path(root or repo_root()) / RECOVERY_OUTPUT_DIR / "analysis.json"
    )
    mismatches: list[str] = []
    for key in REGISTERED_INTERVAL_KEYS:
        if abs(
            float(reproduced[key]["primary"]["mean"])
            - float(archived[key]["primary"]["mean"])
        ) > 1e-12:
            mismatches.append(key)
    natural = reproduced["h1_natural_correspondence"]
    archived_natural = archived["h1_natural_correspondence"]
    if abs(
        float(natural["mean_cosine"]) - float(archived_natural["mean_cosine"])
    ) > 1e-12:
        mismatches.append("h1_natural_correspondence")
    for family in CONTROL_FAMILIES:
        if abs(
            float(
                reproduced["h1_family_control_relative_tvd"][family]["primary"][
                    "mean"
                ]
            )
            - float(
                archived["h1_family_control_relative_tvd"][family]["primary"][
                    "mean"
                ]
            )
        ) > 1e-12:
            mismatches.append(f"h1_family_control_relative_tvd.{family}")
        if abs(
            float(natural["family_correspondence"][family]["mean_cosine"])
            - float(
                archived_natural["family_correspondence"][family]["mean_cosine"]
            )
        ) > 1e-12:
            mismatches.append(f"h1_natural_family.{family}")
    replay = reproduced["scientific_replay"]
    archived_replay = archived["scientific_replay"]
    for field in (
        "mean_treatment_state_cosine_DA_onto_BA",
        "mean_treatment_readout_sign_agreement",
    ):
        if abs(float(replay[field]) - float(archived_replay[field])) > 1e-12:
            mismatches.append(f"scientific_replay.{field}")
    if (
        reproduced["isotropic_instrument"]["routing_null_classification"]
        != archived["isotropic_instrument"]["routing_null_classification"]
    ):
        mismatches.append("isotropic_instrument")
    if mismatches:
        raise PreflightError(
            "reproduced estimands differ from the archived analysis: "
            + ", ".join(mismatches)
        )
    return {
        "ok": True,
        "matched_archived_analysis": True,
        "full": reproduced,
    }


def _prompt_maps(prompt: dict[str, Any]) -> dict[str, Any]:
    packs = list(prompt["packs"])
    treat_plus = next(
        pack
        for pack in packs
        if pack["is_treatment"] and float(pack["sign"]) == 1.0
    )
    families: dict[str, list[dict[str, Any]]] = {
        name: [] for name in CONTROL_FAMILIES
    }
    for pack in packs:
        if pack["is_treatment"] or float(pack["sign"]) != 1.0:
            continue
        families[str(pack["family"])].append(pack)
    return {
        "treat_plus": treat_plus,
        "families": families,
        "topic": str(prompt["topic"]),
        "record_id": str(prompt["record_id"]),
    }


def retrospective_sensitivity(
    prompts: list[dict[str, Any]],
    registered: dict[str, Any],
) -> dict[str, Any]:
    topics = [str(row["topic"]) for row in prompts]
    maps = [_prompt_maps(row) for row in prompts]
    family_tvd = {family: [] for family in CONTROL_FAMILIES}
    lexical_tvd = []
    shared_draw_tvd: dict[str, dict[str, list[float]]] = {
        family: {} for family in CONTROL_FAMILIES
    }
    replay_treat = []
    replay_control = []
    for item in maps:
        treat = item["treat_plus"]
        replay_treat.append(
            float(treat["scientific_replay"]["state_cosine_DA_onto_BA"])
        )
        lex_vals = []
        control_replay = []
        for family in CONTROL_FAMILIES:
            packs = item["families"][family]
            family_tvd[family].append(
                float(np.mean([float(pack["tvd_vs_A"]["B"]) for pack in packs]))
            )
            for pack in packs:
                name = str(pack["direction"])
                shared_draw_tvd[family].setdefault(name, []).append(
                    float(treat["tvd_vs_A"]["B"]) - float(pack["tvd_vs_A"]["B"])
                )
                control_replay.append(
                    float(pack["scientific_replay"]["state_cosine_DA_onto_BA"])
                )
            if family.startswith("lexical_"):
                lex_vals.extend(float(pack["tvd_vs_A"]["B"]) for pack in packs)
        lexical_tvd.append(
            float(treat["tvd_vs_A"]["B"]) - float(np.mean(lex_vals))
        )
        replay_control.append(float(np.mean(control_replay)))

    loto = {}
    for key in REGISTERED_INTERVAL_KEYS:
        means = registered[key]["topic_means"]
        rows = []
        ordered_topics = sorted(means)
        for omitted in ordered_topics:
            remaining = [
                float(means[topic])
                for topic in ordered_topics
                if topic != omitted
            ]
            interval = topic_student_t_interval(remaining)
            rows.append({"omitted_topic": omitted, **interval})
        loto[key] = {
            "analysis_class": "retrospective_sensitivity",
            "rows": rows,
            "min_mean": min(row["mean"] for row in rows),
            "max_mean": max(row["mean"] for row in rows),
            "n_intervals_excluding_zero": sum(
                1
                for row in rows
                if row["low"] > 0.0 or row["high"] < 0.0
            ),
        }

    shared = {}
    for family in CONTROL_FAMILIES:
        draw_reports = []
        for name, values in sorted(shared_draw_tvd[family].items()):
            if len(values) != N_PROMPTS:
                raise PreflightError(
                    f"shared draw {name} is not present on all prompts"
                )
            draw_reports.append(
                {
                    "direction": name,
                    "topic_aggregate": aggregate_topic_contrast(values, topics),
                }
            )
        draw_means = [
            row["topic_aggregate"]["primary"]["mean"] for row in draw_reports
        ]
        shared[family] = {
            "analysis_class": "retrospective_sensitivity",
            "n_shared_draws": len(draw_reports),
            "draws": draw_reports,
            "draw_mean_of_topic_means": float(np.mean(draw_means)),
            "draw_sd_of_topic_means": float(np.std(draw_means, ddof=1)),
            "n_draw_intervals_excluding_zero": sum(
                1
                for row in draw_reports
                if row["topic_aggregate"]["primary"]["low"] > 0.0
                or row["topic_aggregate"]["primary"]["high"] < 0.0
            ),
            "note": (
                "Control directions are shared across prompts. Draw-level "
                "summaries use one topic-level mean per shared draw rather "
                "than treating prompt-by-draw cells as independent."
            ),
        }

    family_h1 = {
        family: {
            "absolute_tvd": aggregate_topic_contrast(family_tvd[family], topics),
            "natural_cosine": registered["h1_natural_correspondence"][
                "family_correspondence"
            ][family]["topic_uncertainty"],
            "treatment_minus_family_tvd": registered[
                "h1_family_control_relative_tvd"
            ][family],
            "treatment_minus_family_cosine": registered[
                "h1_natural_correspondence"
            ]["family_correspondence"][family]["treatment_minus_family"],
        }
        for family in CONTROL_FAMILIES
    }
    return {
        "analysis_class": "retrospective_sensitivity",
        "post_hoc_acceptance_threshold_introduced": False,
        "h1_family_absolute": family_h1,
        "h1_lexical_control_relative_tvd": aggregate_topic_contrast(
            lexical_tvd, topics
        ),
        "shared_draw_h1_tvd": shared,
        "leave_one_topic_out": loto,
        "topic_heterogeneity": {
            key: {
                "topic_means": registered[key]["topic_means"],
                "min": min(registered[key]["topic_means"].values()),
                "max": max(registered[key]["topic_means"].values()),
                "n_positive_topics": sum(
                    1
                    for value in registered[key]["topic_means"].values()
                    if value > 0.0
                ),
            }
            for key in REGISTERED_INTERVAL_KEYS
        },
        "scientific_replay_vs_controls": {
            "treatment_mean_state_cosine": float(np.mean(replay_treat)),
            "control_mean_state_cosine": aggregate_topic_contrast(
                replay_control, topics
            ),
            "treatment_minus_control": aggregate_topic_contrast(
                [
                    float(treat) - float(control)
                    for treat, control in zip(
                        replay_treat, replay_control, strict=True
                    )
                ],
                topics,
            ),
        },
        "treatment_natural_cosine": registered["h1_natural_correspondence"][
            "topic_uncertainty"
        ],
        "n_treatment_replay_sign_agreements": int(
            round(
                float(
                    registered["scientific_replay"][
                        "mean_treatment_readout_sign_agreement"
                    ]
                )
                * N_PROMPTS
            )
        ),
    }


def write_figures(
    registered: dict[str, Any],
    retrospective: dict[str, Any],
    dest: Path,
) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    h1_rows = [
        {
            "label": "treatment TVD",
            **_primary(registered["h1_treatment_tvd"]),
        }
    ]
    for family in CONTROL_FAMILIES:
        h1_rows.append(
            {
                "label": f"{family} TVD",
                **_primary(
                    retrospective["h1_family_absolute"][family]["absolute_tvd"]
                ),
            }
        )
        h1_rows.append(
            {
                "label": f"treatment − {family}",
                **_primary(
                    registered["h1_family_control_relative_tvd"][family]
                ),
            }
        )
    forest_intervals(
        dest / "h1_routing_magnitude_and_controls.svg",
        h1_rows,
        title="H1 routing magnitude and control-relative TVD",
        xlabel="Topic-level mean TVD or control-relative contrast",
    )
    written.append("h1_routing_magnitude_and_controls.svg")

    cosine_rows = [
        {
            "label": "treatment natural cosine",
            **_primary(retrospective["treatment_natural_cosine"]),
        }
    ]
    for family in CONTROL_FAMILIES:
        cosine_rows.append(
            {
                "label": f"{family} natural cosine",
                **_primary(
                    retrospective["h1_family_absolute"][family]["natural_cosine"]
                ),
            }
        )
        cosine_rows.append(
            {
                "label": f"treatment − {family} cosine",
                **_primary(
                    retrospective["h1_family_absolute"][family][
                        "treatment_minus_family_cosine"
                    ]
                ),
            }
        )
    forest_intervals(
        dest / "h1_natural_pattern_specificity.svg",
        cosine_rows,
        title="H1 natural-pattern correspondence",
        xlabel="Topic-level mean cosine with discovery-only natural pattern",
    )
    written.append("h1_natural_pattern_specificity.svg")

    forest_intervals(
        dest / "h2_readout_contrasts.svg",
        [
            {
                "label": "B − C control-relative",
                **_primary(registered["h2_B_minus_C"]),
            },
            {
                "label": "D − A control-relative",
                **_primary(registered["h2_D_minus_A"]),
            },
            {
                "label": "C − A secondary",
                **_primary(registered["h2_C_minus_A_secondary"]),
            },
        ],
        title="H2 routing-mediated versus fixed-routing readout",
        xlabel="Topic-level mean readout contrast",
    )
    written.append("h2_readout_contrasts.svg")

    forest_intervals(
        dest / "h3_odd_even_feedback.svg",
        [
            {
                "label": "odd control-relative",
                **_primary(registered["h3_odd_control_relative"]),
            },
            {
                "label": "even control-relative",
                **_primary(registered["h3_even_control_relative"]),
            },
        ],
        title="H3 directional and sign-symmetric feedback",
        xlabel="Topic-level mean control-relative feedback",
    )
    written.append("h3_odd_even_feedback.svg")

    shortened = {
        (topic[:28] + "…" if len(topic) > 29 else topic): value
        for topic, value in registered["h1_treatment_tvd"]["topic_means"].items()
    }
    topic_means_plot(
        dest / "h1_topic_heterogeneity.svg",
        shortened,
        title="H1 treatment TVD by topic",
        ylabel="Topic mean TVD",
    )
    written.append("h1_topic_heterogeneity.svg")

    grouped_bars(
        dest / "h1_family_absolute_tvd.svg",
        ["treatment", *CONTROL_FAMILIES],
        [
            {
                "label": "mean TVD",
                "values": [
                    registered["h1_treatment_tvd"]["primary"]["mean"],
                    *[
                        retrospective["h1_family_absolute"][family][
                            "absolute_tvd"
                        ]["primary"]["mean"]
                        for family in CONTROL_FAMILIES
                    ],
                ],
            }
        ],
        title="H1 absolute routing TVD: treatment and six control families",
        ylabel="Topic-level mean TVD",
    )
    written.append("h1_family_absolute_tvd.svg")
    return written


def run_t017_synthesis(*, root: Path | None = None) -> dict[str, Any]:
    if SEALED_TEST_ACCESSED:
        raise PreflightError("sealed-test access remains unauthorized")
    base = Path(root or repo_root())
    dest = base / "execution_records" / "t017"
    hashes = authenticate_invocation_hashes(base)
    prompts = collect_retrieved_prompts(base / RECOVERY_OUTPUT_DIR)
    sample = verify_sample_membership(prompts, root=base)
    integrity = verify_numerical_and_mechanical_integrity(prompts)
    reproduced = reproduce_registered_estimands(prompts, root=base)
    registered = reproduced["full"]
    retrospective = retrospective_sensitivity(prompts, registered)
    figures = write_figures(registered, retrospective, dest / "figures")
    prompt_table = []
    for prompt in prompts:
        item = _prompt_maps(prompt)
        treat = item["treat_plus"]
        prompt_table.append(
            {
                "record_id": item["record_id"],
                "topic": item["topic"],
                "n_forwards": prompt.get("n_forwards"),
                "treatment_tvd_B": float(treat["tvd_vs_A"]["B"]),
                "treatment_B_minus_C": float(treat["readout"]["B"])
                - float(treat["readout"]["C"]),
                "treatment_D_minus_A": float(treat["readout"]["D"])
                - float(treat["readout"]["A"]),
                "treatment_C_minus_A": float(treat["readout"]["C"])
                - float(treat["readout"]["A"]),
                "replay_state_cosine": float(
                    treat["scientific_replay"]["state_cosine_DA_onto_BA"]
                ),
                "replay_sign_agreement": bool(
                    treat["scientific_replay"]["readout_sign_agreement"]
                ),
            }
        )
    summary = {
        "ok": True,
        "task": "T017",
        "baseline": BASELINE,
        "paid_execution_authorized": False,
        "additional_expenditure_usd": 0.0,
        "sealed_test_accessed": False,
        "ipr03_cleared": False,
        "confirmatory_protocol_activated": False,
        "confirmatory_significance_claimed": False,
        "n_prompts": 24,
        "n_topics": 12,
        "n_forwards": 3696,
        "authentication": hashes,
        "sample": sample,
        "integrity": integrity,
        "registered_reproduction": {
            "ok": True,
            "matched_archived_analysis": True,
            "h1_treatment_tvd": registered["h1_treatment_tvd"]["primary"],
            "h1_natural_mean_cosine": registered["h1_natural_correspondence"][
                "mean_cosine"
            ],
            "h1_natural_topic_interval": registered["h1_natural_correspondence"][
                "topic_uncertainty"
            ]["primary"],
            "h2_B_minus_C": registered["h2_B_minus_C"]["primary"],
            "h2_D_minus_A": registered["h2_D_minus_A"]["primary"],
            "h2_C_minus_A_secondary": registered["h2_C_minus_A_secondary"][
                "primary"
            ],
            "h3_odd": registered["h3_odd_control_relative"]["primary"],
            "h3_even": registered["h3_even_control_relative"]["primary"],
            "isotropic_instrument": registered["isotropic_instrument"],
            "scientific_replay": registered["scientific_replay"],
            "h1_family_control_relative_tvd": {
                family: registered["h1_family_control_relative_tvd"][family][
                    "primary"
                ]
                for family in CONTROL_FAMILIES
            },
            "h1_family_natural_correspondence": {
                family: {
                    "mean_cosine": registered["h1_natural_correspondence"][
                        "family_correspondence"
                    ][family]["mean_cosine"],
                    "treatment_minus_family": registered[
                        "h1_natural_correspondence"
                    ]["family_correspondence"][family]["treatment_minus_family"][
                        "primary"
                    ],
                }
                for family in CONTROL_FAMILIES
            },
        },
        "retrospective": {
            "leave_one_topic_out_h1_mean_range": [
                retrospective["leave_one_topic_out"]["h1_treatment_tvd"][
                    "min_mean"
                ],
                retrospective["leave_one_topic_out"]["h1_treatment_tvd"][
                    "max_mean"
                ],
            ],
            "leave_one_topic_out_h1_intervals_excluding_zero": retrospective[
                "leave_one_topic_out"
            ]["h1_treatment_tvd"]["n_intervals_excluding_zero"],
            "lexical_control_relative_tvd": retrospective[
                "h1_lexical_control_relative_tvd"
            ]["primary"],
            "shared_draw_h1_tvd": {
                family: {
                    "draw_mean_of_topic_means": retrospective[
                        "shared_draw_h1_tvd"
                    ][family]["draw_mean_of_topic_means"],
                    "draw_sd_of_topic_means": retrospective["shared_draw_h1_tvd"][
                        family
                    ]["draw_sd_of_topic_means"],
                    "n_draw_intervals_excluding_zero": retrospective[
                        "shared_draw_h1_tvd"
                    ][family]["n_draw_intervals_excluding_zero"],
                }
                for family in CONTROL_FAMILIES
            },
        },
        "figures": figures,
        "stop": "Stop for research-lead audit.",
    }
    registered_out = {
        key: registered[key]
        for key in (
            "h1_treatment_tvd",
            "h1_family_control_relative_tvd",
            "h1_natural_correspondence",
            "h2_B_minus_C",
            "h2_D_minus_A",
            "h2_C_minus_A_secondary",
            "h2_family_B_minus_C",
            "h2_family_D_minus_A",
            "h3_odd_control_relative",
            "h3_even_control_relative",
            "h3_family_odd",
            "h3_family_even",
            "isotropic_instrument",
            "scientific_replay",
        )
    }
    _write(dest / "authentication.json", hashes)
    _write(dest / "sample_membership.json", sample)
    _write(dest / "integrity.json", integrity)
    _write(dest / "registered_estimands.json", registered_out)
    _write(dest / "retrospective_sensitivity.json", retrospective)
    _write(dest / "prompt_level_table.json", {"ok": True, "prompts": prompt_table})
    _write(dest / "summary.json", summary)
    return summary
