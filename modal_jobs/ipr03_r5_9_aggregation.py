"""IPR-03-R5.9 detached aggregation-only recovery on Modal.

The application defines one CPU function. It aggregates existing durable
results and defines no statistical-unit worker.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

from routerinterp.execution.budget import PreflightError  # noqa: E402
from routerinterp.representations.ipr03_r4.spec import (  # noqa: E402
    MODAL_VOLUME_MOUNT,
    MODAL_VOLUME_NAME,
    PAID_EXECUTE_ENV,
)
from routerinterp.representations.ipr03_r5.aggregation_only import (  # noqa: E402
    INVOCATION_ID,
    PROPOSED_CEILING_USD,
    PROPOSED_TIMEOUT_SECONDS,
    REMOTE_OUTPUT,
    SOURCE_REMOTE_OUTPUT,
)
from routerinterp.representations.ipr03_r5.aggregation_only_authorization import (  # noqa: E402
    CAMPAIGN_EXECUTE_ENV,
    CAMPAIGN_INVOCATION_ENV,
    require_aggregation_authorized,
)
from routerinterp.representations.ipr03_r5.parallel_campaign import (  # noqa: E402
    CAMPAIGN_ID,
    WORKER_CPU,
    WORKER_MEMORY_MIB,
    atomic_write_json,
)

APP_NAME = "routerinterp-ipr03-r5-9-aggregation-only-recovery"
AGGREGATION_NONPREEMPTIBLE = True
FAILED_R58_APP_ID = "ap-XcLLninhmK36RTwGNH8MaT"
LIFECYCLE_DIR = (
    ROOT / "execution_records/ipr_03_r5_9/lifecycle" / CAMPAIGN_ID / INVOCATION_ID
)
OUTPUT_DIR = Path(MODAL_VOLUME_MOUNT) / REMOTE_OUTPUT
SOURCE_DIR = Path(MODAL_VOLUME_MOUNT) / SOURCE_REMOTE_OUTPUT

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)


def build_image() -> modal.Image:
    if modal.is_local():
        from modal_jobs.ipr03_r5_9_image import build_local_image

        return build_local_image()
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5", "scikit-learn==1.6.1")
        .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
        .env({"PYTHONPATH": "/root/src:/root", "ROUTERINTERP_ROOT": "/root"})
    )


IMAGE = build_image()
FUNCTION_ENV = {
    "ROUTERINTERP_ROOT": "/root",
    PAID_EXECUTE_ENV: "1",
    CAMPAIGN_EXECUTE_ENV: "1",
    CAMPAIGN_INVOCATION_ENV: INVOCATION_ID,
}


def _persist(name: str, payload: Any) -> None:
    atomic_write_json(LIFECYCLE_DIR / name, payload)


@app.function(
    image=IMAGE,
    volumes={MODAL_VOLUME_MOUNT: volume},
    env=FUNCTION_ENV,
    cpu=WORKER_CPU,
    memory=WORKER_MEMORY_MIB,
    timeout=PROPOSED_TIMEOUT_SECONDS,
    retries=0,
    max_containers=1,
    single_use_containers=True,
    nonpreemptible=AGGREGATION_NONPREEMPTIBLE,
)
def aggregation_only(payload: dict[str, Any]) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r5.aggregation_only import (
        record_execution_environment,
        run_aggregation_only,
    )

    payload = {
        **payload,
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "kind": "final_aggregation",
    }
    require_aggregation_authorized(payload)
    volume.reload()
    execution_git_sha = str(payload.get("execution_git_sha") or "")
    record_execution_environment(OUTPUT_DIR, execution_git_sha)
    volume.commit()
    try:
        return run_aggregation_only(
            OUTPUT_DIR,
            source_dir=SOURCE_DIR,
            execution_git_sha=execution_git_sha,
            volume_root=Path(MODAL_VOLUME_MOUNT),
        )
    finally:
        volume.commit()


def launch() -> dict[str, Any]:
    from modal_jobs.ipr03_r4_gpu_engineering import (
        close_detached_app_context,
        open_detached_app_context,
    )
    from routerinterp.representations.ipr03_r4.benchmark import local_execution_git_sha
    from routerinterp.representations.ipr03_r5.aggregation_only import load_manifest
    from routerinterp.representations.ipr03_r5.campaign import (
        reserve_parallel_campaign,
    )
    from routerinterp.representations.t011_r2.expenditure import reserve_t011_r2_launch

    require_aggregation_authorized(
        {
            "campaign_id": CAMPAIGN_ID,
            "invocation_id": INVOCATION_ID,
            "kind": "final_aggregation",
        }
    )
    if __import__("os").environ.get(PAID_EXECUTE_ENV) != "1":
        raise PreflightError("paid execution environment is not enabled")
    execution_git_sha = str(local_execution_git_sha() or "")
    if len(execution_git_sha) != 40:
        raise PreflightError("execution git SHA is unavailable")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
    ).strip()
    if dirty:
        raise PreflightError("launch requires a clean checkout of tracked files")
    if LIFECYCLE_DIR.exists() and any(LIFECYCLE_DIR.iterdir()):
        raise PreflightError("aggregation-only invocation already has launch evidence")
    termination_path = (
        ROOT
        / "execution_records/ipr_03_r5_8/lifecycle"
        / CAMPAIGN_ID
        / "IPR-03-R5_8-production-1"
    )
    finals = sorted(termination_path.glob("recovery_*.json"))
    verified = False
    for path in finals:
        termination = json.loads(path.read_text()).get("termination") or {}
        if (
            termination.get("verified") is True
            and termination.get("app_id") == FAILED_R58_APP_ID
            and termination.get("state") == "STOPPED"
        ):
            verified = True
    if not verified:
        raise PreflightError("R5.8 application termination is not verified")
    load_manifest(ROOT)
    apps = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "modal", "app", "list", "--json"], text=True
        )
    )
    running = [row for row in apps if row.get("state") != "stopped"]
    if running:
        raise PreflightError(f"running Modal applications prevent launch: {running}")

    stage = reserve_parallel_campaign(
        campaign_id=CAMPAIGN_ID,
        invocation_id=INVOCATION_ID,
        reservation_usd=PROPOSED_CEILING_USD,
        campaign_ceiling_usd=PROPOSED_CEILING_USD,
    )
    project = reserve_t011_r2_launch(
        run_id=INVOCATION_ID, amount_usd=PROPOSED_CEILING_USD
    )
    _persist(
        "reservation.json",
        {
            "stage_ledger": stage,
            "project_ledger": project,
            "ceiling_usd": PROPOSED_CEILING_USD,
            "execution_git_sha": execution_git_sha,
        },
    )
    app_id = open_detached_app_context(app)
    _persist(
        "app_identity.json",
        {
            "app_id": app_id,
            "campaign_id": CAMPAIGN_ID,
            "invocation_id": INVOCATION_ID,
            "execution_git_sha": execution_git_sha,
            "detached": True,
        },
    )
    try:
        call = aggregation_only.spawn(
            {"execution_git_sha": execution_git_sha, "kind": "final_aggregation"}
        )
    except BaseException as exc:
        from routerinterp.representations.t011_r2.t010_reuse import stop_and_verify_app

        stop = stop_and_verify_app(app_id)
        _persist(
            "spawn_failure.json",
            {"app_id": app_id, "error": f"{type(exc).__name__}: {exc}", "stop": stop},
        )
        close_detached_app_context()
        raise
    record = {
        "app_id": app_id,
        "function_call_id": str(call.object_id),
        "campaign_id": CAMPAIGN_ID,
        "invocation_id": INVOCATION_ID,
        "execution_git_sha": execution_git_sha,
        "detached": True,
        "statistical_workers": 0,
        "configuration": {
            "containers": 1,
            "cpu_cores": WORKER_CPU,
            "memory_mib": WORKER_MEMORY_MIB,
            "timeout_seconds": PROPOSED_TIMEOUT_SECONDS,
            "nonpreemptible": AGGREGATION_NONPREEMPTIBLE,
            "automatic_retries": 0,
            "ceiling_usd": PROPOSED_CEILING_USD,
        },
        "launched_at_unix": time.time(),
    }
    _persist("launch_identity.json", record)
    close_detached_app_context()
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args(argv)
    if args.launch:
        print(json.dumps(launch(), indent=2, sort_keys=True, default=str))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PreflightError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
