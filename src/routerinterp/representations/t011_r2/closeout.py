"""IER-01-R2 closeout: git-bound extraction seals, consistency, billing, ledger."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.spec import (
    N_BOOTSTRAP,
    PAIRED_EXTRACTION_DIRNAME,
    PAIRED_EXTRACTION_RUN_ID,
    PAIRED_EXTRACTION_SEAL_COMMIT,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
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


def _git_show_text(commit: str, relpath: str) -> str:
    from routerinterp.datasets.paths import repo_root

    proc = subprocess.run(
        ["git", "show", f"{commit}:{relpath}"],
        cwd=repo_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise PreflightError(
            f"unable to load git blob {commit}:{relpath}: {proc.stderr.strip()}"
        )
    return proc.stdout


def load_paired_extraction_seal_manifest(
    *,
    commit: str = PAIRED_EXTRACTION_SEAL_COMMIT,
) -> dict[str, Any]:
    """Load artifact_hashes.json sealed at the Path-C extraction commit."""
    rel = f"execution_records/t011_r2/{PAIRED_EXTRACTION_DIRNAME}/artifact_hashes.json"
    return json.loads(_git_show_text(commit, rel))


def match_extraction_against_committed_seal(
    artifact_dir: Path,
    *,
    commit: str = PAIRED_EXTRACTION_SEAL_COMMIT,
) -> dict[str, Any]:
    """Return whether launch/monitor/retrieve match the git-committed 530dab1 seal."""
    artifact_dir = Path(artifact_dir)
    manifest = load_paired_extraction_seal_manifest(commit=commit)
    required = ("launch.json", "monitor.json", "retrieve.json")
    verified: dict[str, Any] = {}
    all_match = True
    for name in required:
        path = artifact_dir / name
        if not path.is_file():
            return {
                "ok": False,
                "matched": False,
                "commit": commit,
                "missing": name,
            }
        expected = str((manifest.get(name) or {}).get("sha256") or "")
        observed = sha256_file(path)
        match = bool(expected) and observed == expected
        all_match = all_match and match
        verified[name] = {
            "sha256": observed,
            "expected": expected,
            "match": match,
        }
    return {
        "ok": all_match,
        "matched": all_match,
        "commit": commit,
        "manifest_source": (
            f"{commit}:execution_records/t011_r2/"
            f"{PAIRED_EXTRACTION_DIRNAME}/artifact_hashes.json"
        ),
        "verified": verified,
    }


def verify_stage_hashes(
    artifact_dir: Path,
    *,
    required: tuple[str, ...] = (
        "launch.json",
        "monitor.json",
        "retrieve.json",
        "analyze.json",
    ),
) -> dict[str, Any]:
    """Verify on-disk artifacts against hashes sealed when each stage ran."""
    artifact_dir = Path(artifact_dir)
    hashes_path = artifact_dir / "stage_hashes.json"
    if not hashes_path.is_file():
        raise PreflightError(
            "closeout requires stage_hashes.json written when stages ran "
            "(IER-01-F4; refuse tautological re-read verification)"
        )
    sealed = json.loads(hashes_path.read_text(encoding="utf-8"))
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


def verify_closeout_artifact_seals(
    artifact_dir: Path,
    *,
    require_committed_extraction_seal: bool = False,
) -> dict[str, Any]:
    """Bind historical extraction to 530dab1 when matched; else require stage seals.

    Analyze must always be sealed at execution time into stage_hashes.json.
    When ``require_committed_extraction_seal`` is True (CPU analysis production
    closeout), refuse the runtime-stage-hash fallback for launch/monitor/retrieve.
    """
    artifact_dir = Path(artifact_dir)
    required_files = ("launch.json", "monitor.json", "retrieve.json", "analyze.json")
    missing = [name for name in required_files if not (artifact_dir / name).is_file()]
    if missing:
        raise PreflightError(f"closeout missing required artifacts: {missing}")

    extraction = match_extraction_against_committed_seal(artifact_dir)
    if extraction["matched"]:
        # Operative seal is the git-committed manifest; analyze seals at runtime.
        analyze_seal = verify_stage_hashes(artifact_dir, required=("analyze.json",))
        # Refuse post-hoc reseal of historical files with conflicting stage hashes.
        hashes_path = artifact_dir / "stage_hashes.json"
        sealed = json.loads(hashes_path.read_text(encoding="utf-8"))
        for name in ("launch.json", "monitor.json", "retrieve.json"):
            if name not in sealed:
                continue
            expected = extraction["verified"][name]["sha256"]
            staged = str((sealed[name] or {}).get("sha256") or "")
            if staged and staged != expected:
                raise PreflightError(
                    f"stage_hashes.json conflicts with committed 530dab1 seal "
                    f"for {name}"
                )
        return {
            "ok": True,
            "mode": "git_committed_extraction_plus_runtime_analyze",
            "extraction_seal": extraction,
            "analyze_seal": analyze_seal,
            "verified": {
                **{
                    k: {"sha256": v["sha256"], "ok": True}
                    for k, v in extraction["verified"].items()
                },
                **analyze_seal["verified"],
            },
        }

    if require_committed_extraction_seal:
        raise PreflightError(
            "CPU analysis closeout requires launch/monitor/retrieve to match "
            "the committed 530dab1 paired_extraction seal; runtime resealing "
            "fallback is prohibited for this run"
        )

    # Synthetic / non-historical path: all four stages sealed when they ran.
    stage = verify_stage_hashes(artifact_dir)
    return {
        "ok": True,
        "mode": "runtime_stage_hashes",
        "extraction_seal": extraction,
        "analyze_seal": stage,
        "verified": stage["verified"],
    }


def _top_level_app_id(launch: dict[str, Any]) -> str | None:
    value = launch.get("app_id") or launch.get("launch_id")
    return str(value) if value else None


def _any_recorded_app_id(launch: dict[str, Any] | None) -> str | None:
    if not launch:
        return None
    nested = launch.get("launch") if isinstance(launch.get("launch"), dict) else {}
    for candidate in (
        launch.get("app_id"),
        launch.get("launch_id"),
        nested.get("app_id"),
        nested.get("launch_id"),
    ):
        if candidate:
            return str(candidate)
    return None


def _execution_sha_from_launch(launch: dict[str, Any]) -> str | None:
    nested = launch.get("launch") if isinstance(launch.get("launch"), dict) else {}
    pre = nested.get("preflight") if isinstance(nested.get("preflight"), dict) else {}
    for candidate in (
        launch.get("git_commit_sha"),
        nested.get("git_commit_sha"),
        pre.get("git_commit_sha"),
    ):
        if candidate:
            return str(candidate)
    return None


def gpu_jobs_executed_from_launch(launch: dict[str, Any] | None) -> bool:
    """True when a Modal app id was recorded under either key, independent of ok."""
    if not launch or launch.get("refused"):
        return False
    return _any_recorded_app_id(launch) is not None


def assert_closeout_consistency(
    *,
    launch: dict[str, Any],
    monitor: dict[str, Any],
    retrieve: dict[str, Any],
    analyze: dict[str, Any],
) -> dict[str, Any]:
    """Refuse inconsistent or incomplete launch/monitor/retrieve/analyze artifacts."""
    errors: list[str] = []

    if launch.get("ok") is not True:
        errors.append("launch ok is not true")
    if launch.get("refused"):
        errors.append("launch refused")
    launch_app = _top_level_app_id(launch)
    if not launch_app:
        errors.append("launch missing top-level app_id/launch_id")

    monitor_app = monitor.get("app_id")
    if not monitor_app:
        errors.append("monitor missing app_id")
    elif launch_app and str(monitor_app) != str(launch_app):
        errors.append(
            f"app_id mismatch launch={launch_app} monitor={monitor_app}"
        )
    stop = monitor.get("stop_evidence") or {}
    stop_app = stop.get("app_id")
    if not stop_app:
        errors.append("stop_evidence missing app_id")
    elif launch_app and str(stop_app) != str(launch_app):
        errors.append("stop_evidence app_id does not match launch")
    if not monitor.get("verified_termination"):
        errors.append("monitor verified_termination is not true")
    if monitor.get("ok") is not True:
        errors.append("monitor ok is not true")

    launch_sha = _execution_sha_from_launch(launch)
    if not launch_sha:
        errors.append("launch missing execution_sha/git_commit_sha")

    if retrieve.get("ok") is not True:
        errors.append("retrieve ok is not true")
    if retrieve.get("genuine_artifacts") is not True:
        errors.append("retrieve genuine_artifacts is not true")
    if retrieve.get("synthetic") is True:
        errors.append("retrieve is synthetic")

    sessions = retrieve.get("sessions") or {}
    for sid in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
        if sid not in sessions:
            errors.append(f"retrieve missing session {sid}")

    retrieve_shas: set[str] = set()
    for sid in (PROPOSED_SESSION_A, PROPOSED_SESSION_B):
        session = sessions.get(sid) or {}
        integ = session.get("integrity") or {}
        binding = integ.get("binding") or {}
        session_shas = {
            str(v)
            for v in (
                integ.get("execution_sha"),
                binding.get("execution_sha"),
            )
            if v
        }
        if not session_shas:
            errors.append(f"retrieve {sid} missing execution_sha")
        else:
            retrieve_shas.update(session_shas)
            if launch_sha and any(s != str(launch_sha) for s in session_shas):
                errors.append(
                    f"retrieve {sid} execution_sha does not match launch"
                )
        if binding.get("launch_id") and launch_app:
            if str(binding.get("launch_id")) != str(launch_app):
                errors.append(f"retrieve {sid} launch_id != launch app_id")

    if len(retrieve_shas) > 1:
        errors.append(
            "retrieve sessions have inconsistent execution_sha: "
            f"{sorted(retrieve_shas)}"
        )
    if launch_sha and retrieve_shas and str(launch_sha) not in retrieve_shas:
        errors.append(
            "execution_sha mismatch launch="
            f"{launch_sha} retrieve={sorted(retrieve_shas)}"
        )

    if analyze.get("ok") is not True:
        errors.append("analyze ok is not true")
    if analyze.get("synthetic") is True:
        errors.append("analyze is synthetic")
    if analyze.get("genuine_retrieved_activations") is False:
        errors.append("analyze genuine_retrieved_activations is false")

    analyze_sha = analyze.get("execution_sha") or (
        (analyze.get("extractor_provenance") or {}).get("execution_sha")
    )
    if not analyze_sha:
        errors.append("analyze missing execution_sha")
    elif launch_sha and str(analyze_sha) != str(launch_sha):
        errors.append("analyze execution_sha does not match launch")

    n_boot = analyze.get("n_bootstrap")
    if n_boot is None:
        errors.append("analyze missing n_bootstrap")
    elif int(n_boot) != int(N_BOOTSTRAP):
        errors.append(
            f"analyze n_bootstrap must be {N_BOOTSTRAP}; got {n_boot}"
        )

    retrieve_root = retrieve.get("output_root") or retrieve.get("dest_root")
    if not retrieve_root:
        dests = [
            Path(str(s.get("dest"))).parent
            for s in sessions.values()
            if s.get("dest")
        ]
        if dests and len({str(d) for d in dests}) == 1:
            retrieve_root = str(dests[0])
    analyze_root = analyze.get("activations_root")
    if not analyze_root:
        errors.append("analyze missing activations_root")
    elif retrieve_root:
        if Path(str(analyze_root)).resolve() != Path(str(retrieve_root)).resolve():
            errors.append(
                "analyze activations_root does not match retrieve destination"
            )
    elif analyze_root and not retrieve_root:
        errors.append("retrieve missing destination root for activations_root check")

    if errors:
        raise PreflightError(
            "closeout consistency refused (IER-01-F4/R2-F1): " + "; ".join(errors)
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
    launch_app_id: str | None = None,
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
    if isinstance(measured, bool):
        raise PreflightError("billing.measured_usd must not be boolean")
    try:
        measured_f = float(measured)
    except (TypeError, ValueError) as exc:
        raise PreflightError(f"billing.measured_usd invalid: {measured!r}") from exc
    if not math.isfinite(measured_f) or measured_f < 0:
        raise PreflightError("billing.measured_usd must be finite and >= 0")
    billing_app = billing.get("app_id")
    if not billing_app:
        raise PreflightError("billing.app_id required for paid closeout")
    if launch_app_id and str(billing_app) != str(launch_app_id):
        raise PreflightError(
            f"billing.app_id {billing_app} does not match launch app_id "
            f"{launch_app_id}"
        )
    return {
        "ok": True,
        "required": True,
        "source": str(source),
        "measured_usd": measured_f,
        "app_id": str(billing_app),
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


def apply_ledger_accounting_correction(
    *,
    remove_run_id: str,
    reason: str,
    path: Path | None = None,
) -> dict[str, Any]:
    """Attributed removal of a spurious ledger row (R2-F3)."""
    target = path or ledger_path()
    with exclusive_ledger(target):
        ledger = Ledger.load(target)
        if remove_run_id not in ledger.consumed:
            return {
                "ok": True,
                "removed": False,
                "run_id": remove_run_id,
                "reason": reason,
                "ledger_path": str(target),
            }
        removed_amount = float(ledger.consumed.pop(remove_run_id))
        ledger.save(target)
    return {
        "ok": True,
        "removed": True,
        "run_id": remove_run_id,
        "removed_amount_usd": removed_amount,
        "reason": reason,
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
