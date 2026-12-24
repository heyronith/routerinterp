"""Aggregate retrieved exploratory measurements and write closeout records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.analysis import analyze_prompt_packs
from routerinterp.representations.ipr03_a.costs import verify_actual_forward_counts
from routerinterp.representations.ipr03_a.identity import (
    canonical_invocations,
    recovery_invocations,
)
from routerinterp.representations.ipr03_a.spec import (
    AUTHORIZED_CEILING_USD,
    CAMPAIGN_ID,
    N_PROMPTS,
    PRODUCTION_LOOP_TIMES,
)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PreflightError(f"{path} is not a JSON object")
    return payload


def campaign_invocations(campaign_dir: Path) -> list[dict[str, Any]]:
    dest = Path(campaign_dir)
    recovery = recovery_invocations()
    if any((dest / row["invocation_id"]).is_dir() for row in recovery):
        return recovery
    return canonical_invocations()


def collect_retrieved_prompts(campaign_dir: Path) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for row in campaign_invocations(campaign_dir):
        retrieved = Path(campaign_dir) / row["invocation_id"] / "retrieved"
        matches = list(retrieved.rglob("raw_measurements.json"))
        if not matches:
            raise PreflightError(
                f"missing raw measurements for {row['invocation_id']}"
            )
        payload = _load_json(matches[0])
        chunk = list(payload.get("prompts") or [])
        if len(chunk) != int(row["prompt_count"]):
            raise PreflightError(
                f"{row['invocation_id']} archived {len(chunk)} prompts, "
                f"expected {row['prompt_count']}"
            )
        prompts.extend(chunk)
    if len(prompts) != N_PROMPTS:
        raise PreflightError("retrieved prompt count is not 24")
    return prompts


def closeout_exploratory_campaign(
    campaign_dir: Path,
    *,
    git_commit_sha: str,
    measured_usd: float,
    root: Path | None = None,
) -> dict[str, Any]:
    dest = Path(campaign_dir)
    prompts = collect_retrieved_prompts(dest)
    n_forwards = sum(int(row.get("n_forwards") or 0) for row in prompts)
    forward_check = verify_actual_forward_counts(
        n_forwards=n_forwards,
        n_prompts=len(prompts),
        loop_times=PRODUCTION_LOOP_TIMES,
    )
    analysis = analyze_prompt_packs(prompts, root=root)
    gpu_rows = []
    for row in campaign_invocations(dest):
        invocation_dir = dest / row["invocation_id"]
        stop = invocation_dir / "stop_and_verify.json"
        billing = invocation_dir / "billing.json"
        stop_payload = _load_json(stop) if stop.is_file() else None
        billing_payload = _load_json(billing) if billing.is_file() else None
        verified = bool(
            stop_payload
            and (
                stop_payload.get("verified")
                or stop_payload.get("verified_termination")
            )
        )
        if not verified:
            raise PreflightError(
                f"GPU termination was not verified for {row['invocation_id']}"
            )
        gpu_rows.append(
            {
                "invocation_id": row["invocation_id"],
                "stop": stop_payload,
                "billing": billing_payload,
                "verified_termination": True,
            }
        )
    if measured_usd > AUTHORIZED_CEILING_USD + 1e-12:
        raise PreflightError("measured campaign spend exceeds the authorized ceiling")
    summary = {
        "ok": True,
        "campaign_id": CAMPAIGN_ID,
        "git_commit_sha": git_commit_sha,
        "n_prompts": len(prompts),
        "n_forwards": n_forwards,
        "forward_check": forward_check,
        "measured_usd": float(measured_usd),
        "authorized_ceiling_usd": AUTHORIZED_CEILING_USD,
        "analysis": analysis,
        "gpu_termination": gpu_rows,
        "competing_explanations": analysis.get("competing_explanations"),
        "automatic_relaunch": False,
        "sealed_test_accessed": False,
        "t013_confirmatory_started": False,
        "ipr03_cleared": False,
        "confirmatory_significance_claimed": False,
        "stop": "Stop for independent scientific analysis.",
    }
    _write(dest / "raw_measurements.json", {"ok": True, "prompts": prompts})
    _write(dest / "analysis.json", analysis)
    _write(dest / "closeout.json", summary)
    (dest / "CLOSEOUT.md").write_text(
        "\n".join(
            [
                "# IPR-03-A exploratory pilot closeout",
                "",
                f"Execution commit: `{git_commit_sha}`.",
                f"Measured spend: `${measured_usd:.8f}`.",
                f"Prompts: {len(prompts)}. Forwards: {n_forwards}.",
                "Confirmatory significance is not claimed.",
                "IPR-03 remains uncleared. Sealed-test access did not occur.",
                "Stop for independent scientific analysis.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return summary
