"""Authorized ≤$5 stock xLLM + FA2 install attempt on Modal (ITR-01-R2).

No FA3 compilation. On failure, preserve evidence and fall back to the
documented source-semantics path without claiming stock-kernel equivalence
or automatic F2 clearance.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from typing import Any

from routerinterp.fidelity.path_d import (
    XLLM_PIN,
    investigate_stock_xllm_fa2_feasibility,
)
from routerinterp.fidelity.stock_xllm_modal_feasibility import (
    FA2_INSTALL,
    FA2_PACKAGE,
    FA3_FORBIDDEN,
    FA3_PACKAGE,
)

STOCK_FA2_TASK_ID = "ITR-01-R2"
STOCK_FA2_RUN_ID = "ITR-01-R2-stock-xllm-fa2-install"
STOCK_FA2_CEILING_USD = 5.0


def _spec_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_stock_fa2_install_attempt(
    *,
    allow_pip: bool = True,
    max_runtime_seconds: float = 1200.0,
) -> dict[str, Any]:
    """Attempt FA2 + xLLM stock install; never enable FA3."""
    t0 = time.time()
    if os.environ.get("ENABLE_FLASH_ATTENTION_3", "").lower() == "true":
        raise RuntimeError("FA3 is forbidden; unset ENABLE_FLASH_ATTENTION_3")

    pre = investigate_stock_xllm_fa2_feasibility()
    steps: list[dict[str, Any]] = []
    ok = False
    error: str | None = None

    def _step(name: str, cmd: list[str] | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {"name": name, "cmd": cmd}
        if cmd is None:
            entry["skipped"] = True
            steps.append(entry)
            return entry
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(60.0, max_runtime_seconds / 2),
                check=False,
            )
            entry["returncode"] = proc.returncode
            entry["stdout_tail"] = (proc.stdout or "")[-4000:]
            entry["stderr_tail"] = (proc.stderr or "")[-4000:]
            entry["ok"] = proc.returncode == 0
        except Exception as exc:  # noqa: BLE001
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        steps.append(entry)
        return entry

    if allow_pip and not pre.get("flash_attn_fa2_importable"):
        # Prefer wheel; no FA3.
        _step(
            "pip_install_flash_attn_fa2",
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                FA2_PACKAGE,
                "--no-build-isolation",
            ],
        )
    else:
        _step("pip_install_flash_attn_fa2", None)

    # Do not compile FA3 under any circumstance.
    fa3_probe = {
        "package": FA3_PACKAGE,
        "forbidden": FA3_FORBIDDEN,
        "importable": _spec_available(FA3_PACKAGE),
        "env_enable": os.environ.get("ENABLE_FLASH_ATTENTION_3"),
    }
    if fa3_probe["importable"]:
        error = "FA3 package present; refusing to treat install as success"
    else:
        post = investigate_stock_xllm_fa2_feasibility()
        ok = bool(post.get("stock_xllm_fa2_feasible_on_this_host"))
        if not ok:
            error = "; ".join(post.get("limitations") or ["stock install incomplete"])
        steps.append({"name": "post_feasibility", "report": post, "ok": ok})

    elapsed = time.time() - t0
    return {
        "task_id": STOCK_FA2_TASK_ID,
        "run_id": STOCK_FA2_RUN_ID,
        "ceiling_usd": STOCK_FA2_CEILING_USD,
        "fa3_forbidden": True,
        "fa3_probe": fa3_probe,
        "fa2_install_command": FA2_INSTALL,
        "xllm_commit": XLLM_PIN,
        "pre_feasibility": pre,
        "steps": steps,
        "stock_install_succeeded": ok,
        "stock_kernel_equivalence_claimed": False,
        "automatic_f2_clearance": False,
        "fallback_if_failed": "independent_sdpa_flash_source_semantics",
        "error": error,
        "elapsed_s": elapsed,
        "no_automatic_retries": True,
        "ok": True,  # attempt completed (success or preserved failure)
        "paid_execution": True,
    }
