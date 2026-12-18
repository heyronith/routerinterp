"""IER-01-R1 F4 closeout: stage hashes, consistency, billing, ledger append."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.spec import (
    N_BOOTSTRAP,
    PAIRED_EXTRACTION_RUN_ID,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def sha256_json_payload(payload: Any) -> str:
    """Hash canonical JSON (sorted keys) for in-memory stage sealing."""
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return sha256_bytes(encoded)


def write_stage_artifact(
    artifact_dir: Path,
    stage: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Persist a stage JSON and seal its content hash into stage_hashes.json."""
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if stage not in ("launch", "monitor", "retrieve", "analyze"):
        raise PreflightError(f"unknown closeout stage: {stage}")
    name = f"{stage}.json"
    path = artifact_dir / name
    text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    path.write_text(text, encoding="utf-8")
    digest = sha256_bytes(text.encode("utf-8"))
    hashes_path = artifact_dir / "stage_hashes.json"
    hashes: dict[str, Any] = {}
    if hashes_path.is_file():
        hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
    hashes[name] = {
        "sha256": digest,
        "bytes": len(text.encode("utf-8")),
        "stage": stage,
    }
    hashes_path.write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"path": str(path), "sha256": digest, "stage_hashes": hashes}


def verify_stage_hashes(artifact_dir: Path) -> dict[str, Any]:
    """Verify on-disk artifacts against hashes sealed when each stage ran."""
    artifact_dir = Path(artifact_dir)
    hashes_path = artifact_dir / "stage_hashes.json"
    if not hashes_path.is_file():
        raise PreflightError(
            "closeout requires stage_hashes.json written when stages ran "
            "(IER-01-F4; refuse tautological re-read verification)"
        )
    sealed = json.loads(hashes_path.read_text(encoding="utf-8"))
    required = ("launch.json", "monitor.json", "retrieve.json", "analyze.json")
    missing = [name for name in required if name not in sealed]
    if missing:
        raise PreflightError(f"stage_hashes.json missing entries: {missing}")
    verified: dict[str, Any] = {}
    for name in required:
        path = artifact_dir / name
        if not path.is_file():
            raise PreflightError(f"closeout missing artifact: {name}")
        observed = sha256_file(path)
        expected = str((sealed[name] or {}).get("sha256") or "")
        if not expected or observed != expected:
            raise PreflightError(
                f"closeout stage hash mismatch for {name}: "
                f"expected {expected[:16]}… observed {observed[:16]}…"
            )
        verified[name] = {"sha256": observed, "ok": True}
    return {"ok": True, "verified": verified, "source": str(hashes_path)}


def _app_id_from_launch(launch: dict[str, Any]) -> str | None:
    nested = launch.get("launch") if isinstance(launch.get("launch"), dict) else {}
    return (
        launch.get("app_id")
        or launch.get("launch_id")
        or nested.get("app_id")
        or nested.get("launch_id")
    )


def _execution_sha_from_launch(launch: dict[str, Any]) -> str | None:
    nested = launch.get("launch") if isinstance(launch.get("launch"), dict) else {}
    pre = nested.get("preflight") if isinstance(nested.get("preflight"), dict) else {}
    return (
        launch.get("git_commit_sha")
        or nested.get("git_commit_sha")
        or pre.get("git_commit_sha")
    )


def assert_closeout_consistency(
    *,
    launch: dict[str, Any],
    monitor: dict[str, Any],
    retrieve: dict[str, Any],
    analyze: dict[str, Any],
) -> dict[str, Any]:
    """Refuse inconsistent launch/monitor/retrieve/analyze artifacts."""
    errors: list[str] = []
    launch_app = _app_id_from_launch(launch)
    monitor_app = monitor.get("app_id") or (monitor.get("stop_evidence") or {}).get(
        "app_id"
    )
    if not launch_app:
        errors.append("launch missing app_id/launch_id")
    if monitor_app and launch_app and str(monitor_app) != str(launch_app):
        errors.append(
            f"app_id mismatch launch={launch_app} monitor={monitor_app}"
        )
    stop = monitor.get("stop_evidence") or {}
    if stop.get("app_id") and launch_app and str(stop.get("app_id")) != str(launch_app):
        errors.append("stop_evidence app_id does not match launch")
    if not monitor.get("verified_termination"):
        errors.append("monitor verified_termination is not true")
    if not monitor.get("ok"):
        errors.append("monitor ok is not true")

    launch_sha = _execution_sha_from_launch(launch)
    # Retrieve integrity execution_sha
    retrieve_shas: set[str] = set()
    for sid, session in (retrieve.get("sessions") or {}).items():
        integ = session.get("integrity") or {}
        binding = integ.get("binding") or {}
        for candidate in (
            integ.get("execution_sha"),
            binding.get("execution_sha"),
        ):
            if candidate:
                retrieve_shas.add(str(candidate))
        if binding.get("launch_id") and launch_app:
            if str(binding.get("launch_id")) != str(launch_app):
                errors.append(
                    f"retrieve {sid} launch_id != launch app_id"
                )
    if launch_sha and retrieve_shas and launch_sha not in retrieve_shas:
        errors.append(
            "execution_sha mismatch launch="
            f"{launch_sha} retrieve={sorted(retrieve_shas)}"
        )
    analyze_sha = analyze.get("execution_sha") or (
        (analyze.get("extractor_provenance") or {}).get("execution_sha")
    )
    # Analyze may only expose sha via nested identity; also accept expected via root.
    if analyze.get("ok") and launch_sha:
        # Prefer explicit field if present; else skip if not recorded historically.
        if analyze_sha and str(analyze_sha) != str(launch_sha):
            errors.append("analyze execution_sha does not match launch")

    n_boot = analyze.get("n_bootstrap")
    if n_boot is not None and int(n_boot) != int(N_BOOTSTRAP):
        errors.append(
            f"analyze n_bootstrap must be {N_BOOTSTRAP}; got {n_boot}"
        )

    retrieve_root = retrieve.get("output_root") or retrieve.get("dest_root")
    if not retrieve_root:
        # Fall back to common dest parent of sessions.
        dests = [
            Path(str(s.get("dest"))).parent
            for s in (retrieve.get("sessions") or {}).values()
            if s.get("dest")
        ]
        if dests and len({str(d) for d in dests}) == 1:
            retrieve_root = str(dests[0])
    analyze_root = analyze.get("activations_root")
    if retrieve_root and analyze_root:
        if Path(str(analyze_root)).resolve() != Path(str(retrieve_root)).resolve():
            errors.append(
                "analyze activations_root does not match retrieve destination"
            )

    if errors:
        raise PreflightError(
            "closeout consistency refused (IER-01-F4): " + "; ".join(errors)
        )
    return {
        "ok": True,
        "app_id": launch_app,
        "execution_sha": launch_sha,
        "n_bootstrap": n_boot,
        "retrieve_root": retrieve_root,
        "analyze_root": analyze_root,
    }


def require_billing_for_gpu_jobs(
    *,
    gpu_jobs_executed: bool,
    billing: dict[str, Any] | None,
) -> dict[str, Any]:
    if not gpu_jobs_executed:
        return {"ok": True, "required": False}
    if not isinstance(billing, dict):
        raise PreflightError(
            "closeout refuses gpu_jobs_executed without billing record "
            "(source + measured USD) (IER-01-F4)"
        )
    source = billing.get("source")
    measured = billing.get("measured_usd")
    if not source:
        raise PreflightError("billing.source required for paid closeout")
    if measured is None:
        raise PreflightError("billing.measured_usd required for paid closeout")
    try:
        measured_f = float(measured)
    except (TypeError, ValueError) as exc:
        raise PreflightError(f"billing.measured_usd invalid: {measured!r}") from exc
    if measured_f < 0 or measured_f != measured_f:  # NaN check
        raise PreflightError("billing.measured_usd must be finite and >= 0")
    return {
        "ok": True,
        "required": True,
        "source": str(source),
        "measured_usd": measured_f,
    }


def append_measured_cost_to_ledger(
    *,
    run_id: str,
    amount_usd: float,
    path: Path | None = None,
) -> dict[str, Any]:
    """Record measured spend; refuse silent overwrite of a different amount."""
    target = path or ledger_path()
    with exclusive_ledger(target):
        ledger = Ledger.load(target)
        existing = ledger.consumed.get(run_id)
        if existing is not None:
            if abs(float(existing) - float(amount_usd)) > 1e-9:
                raise PreflightError(
                    f"ledger already consumed {run_id}={existing}; "
                    f"refusing overwrite with {amount_usd}"
                )
            ledger.reserved.pop(run_id, None)
            ledger.save(target)
            return {
                "ok": True,
                "run_id": run_id,
                "amount_usd": float(existing),
                "already_present": True,
                "ledger_path": str(target),
            }
        ledger.reserved.pop(run_id, None)
        ledger.consumed[run_id] = float(amount_usd)
        ledger.save(target)
    return {
        "ok": True,
        "run_id": run_id,
        "amount_usd": float(amount_usd),
        "already_present": False,
        "ledger_path": str(target),
    }


def default_closeout_run_id(launch: dict[str, Any] | None = None) -> str:
    if launch:
        for key in ("run_id",):
            if launch.get(key):
                return str(launch[key])
        nested = launch.get("launch") if isinstance(launch.get("launch"), dict) else {}
        if nested.get("run_id"):
            return str(nested["run_id"])
    return PAIRED_EXTRACTION_RUN_ID
