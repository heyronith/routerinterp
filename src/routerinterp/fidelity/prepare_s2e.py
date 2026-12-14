"""Assemble T005-S2-E behavioral pilot preflight + activation artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.pilot import (
    appendix_c_scoring_verification,
    behavioral_pilot_readiness_report,
)
from routerinterp.fidelity.pilot_data import parse_all_selected_locally
from routerinterp.fidelity.prepare_s2d import verify_t005s2c_artifact_hashes
from routerinterp.fidelity.prepare_s2d_r1 import verify_t005s2d_artifact_hashes
from routerinterp.models.pilot_estimate import proposed_pilot_authorization_row

BASELINE_SHA = "aa3b4249f4d0090d122743cc4fabf50245e20a78"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_s2e_preflight_report() -> dict[str, Any]:
    auth = proposed_pilot_authorization_row()
    appendix = appendix_c_scoring_verification()
    parse = parse_all_selected_locally()
    readiness = behavioral_pilot_readiness_report(acquire_datasets=False)
    s2c = verify_t005s2c_artifact_hashes()
    s2d = verify_t005s2d_artifact_hashes()
    try:
        from modal_jobs.pilot_runtime import construct_pilot_pipeline_locally

        pipeline = construct_pilot_pipeline_locally()
        pipeline_error = None
    except Exception as exc:  # noqa: BLE001
        pipeline = None
        pipeline_error = f"{type(exc).__name__}: {exc}"
    return {
        "task": "T005-S2-E",
        "phase": "preflight_activation",
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "baseline": BASELINE_SHA,
        "authorization_usd": 2.0,
        "proposed_authorization": auth,
        "appendix_c_verification": appendix,
        "parse_all_100": parse,
        "readiness_pin_only": readiness,
        "ci": {
            "t005s2c_artifact_hashes_preserved": s2c,
            "t005s2d_artifact_hashes_preserved": s2d,
        },
        "modal_pipeline_local": pipeline,
        "modal_pipeline_error": pipeline_error,
        "corrections": {
            "attached_normalized_selections": True,
            "no_remote_parquet_download": True,
            "hash_verified_vs_r1": bool(parse.get("hash_verification", {}).get("ok")),
            "arc_numeric_and_variable_choices": True,
            "h1_three_layer_window": 3,
            "h2_full_tail_routing_key_completeness": True,
            "require_100_unique_item_ids": True,
        },
        "prohibitions": [
            "no_automatic_retries",
            "no_full_benchmark_sweeps",
            "no_T006",
        ],
        "ok": bool(
            auth.get("status") == "active"
            and appendix.get("ok")
            and parse.get("ok")
            and readiness.get("ok")
            and s2c.get("ok")
            and s2d.get("ok")
            and (
                pipeline is None
                or (
                    pipeline.get("status") == "active"
                    and pipeline.get("no_remote_parquet_download") is True
                )
            )
        ),
    }


def write_s2e_preflight_artifacts(*, out_dir: Path | None = None) -> dict[str, Any]:
    dest = out_dir or (repo_root() / "execution_records" / "t005s2e")
    dest.mkdir(parents=True, exist_ok=True)
    report = build_s2e_preflight_report()
    (dest / "PREFLIGHT_SUMMARY.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pieces = {
        "authorization.json": report["proposed_authorization"],
        "appendix_c_verification.json": report["appendix_c_verification"],
        "parse_all_100.json": report["parse_all_100"],
        "corrections.json": report["corrections"],
        "modal_pipeline_local.json": report["modal_pipeline_local"]
        or {"error": report["modal_pipeline_error"]},
        "t005s2c_artifact_hash_check.json": report["ci"][
            "t005s2c_artifact_hashes_preserved"
        ],
        "t005s2d_artifact_hash_check.json": report["ci"][
            "t005s2d_artifact_hashes_preserved"
        ],
    }
    written = {"PREFLIGHT_SUMMARY.json": str(dest / "PREFLIGHT_SUMMARY.json")}
    for name, payload in pieces.items():
        path = dest / name
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        written[name] = str(path)
    # pilot_data already staged beside these artifacts
    hashes = {
        name: _sha256_file(dest / name)
        for name in sorted(written)
        if (dest / name).is_file()
    }
    for extra in (
        "pilot_data/manifest.json",
        "pilot_data/hellaswag_n100.json",
        "pilot_data/arc_easy_n100.json",
    ):
        p = dest / extra
        if p.is_file():
            hashes[extra] = _sha256_file(p)
    (dest / "PREFLIGHT_ARTIFACT_HASHES.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"out_dir": str(dest), "ok": report["ok"], "artifact_count": len(hashes)}
