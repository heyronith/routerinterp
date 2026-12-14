"""Independent numerical reference path vs pinned upstream xLLM semantics.

Runtime self-consistency (run twice in our kernels) is **not** independent
validation. This module wires formula-level references
(``runtime.references``) and optional stock-xLLM module differentials
(``runtime.differential``) into an explicit acceptance path for T005-S2-A.
"""

from __future__ import annotations

from typing import Any

from routerinterp.runtime.differential import (
    FIDELITY_LIMITATIONS,
    UNSUPPORTED_WITHOUT_XLLM_EXTENSION,
    differential_report,
    try_import_xllm,
)

XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
REFERENCE_MODULE = "routerinterp.runtime.references"
DIFFERENTIAL_MODULE = "routerinterp.runtime.differential"


def independent_xllm_reference_path() -> dict[str, Any]:
    """Describe and execute the local independent reference gate (CPU-safe)."""
    available, status = try_import_xllm()
    report = differential_report()
    formula = report["formula_level_checks"]
    formula_ok = all(bool(v.get("ok")) for v in formula.values() if isinstance(v, dict))
    upstream = report["upstream_xllm_differential"]
    return {
        "task_id": "T005-S2-A-REF",
        "xllm_commit": XLLM_COMMIT,
        "independent_of_runtime_self_consistency": True,
        "forbidden_as_independent_validation": [
            "run_twice_same_runtime",
            "hooked_equals_unhooked_alone",
            "published_benchmark_score_alone",
        ],
        "reference_module": REFERENCE_MODULE,
        "differential_module": DIFFERENTIAL_MODULE,
        "paths": {
            "formula_level": {
                "description": (
                    "Compare runtime kernels against independently re-derived "
                    "formulas in references.py (must not import runtime kernels)"
                ),
                "status": "executed_local",
                "ok": formula_ok,
                "checks": formula,
            },
            "upstream_xllm_modules": {
                "description": (
                    "Execute stock xLLM modules when importable, with explicit "
                    "substitutions for GroupRMSNorm/mgmm/FA3"
                ),
                "xllm_importable": available,
                "xllm_status": status,
                "executed": bool(upstream.get("executed")),
                "attempt": upstream.get("attempt"),
                "status": (
                    "executed"
                    if upstream.get("executed")
                    else "inaccessible_without_xllm_extension"
                ),
            },
        },
        "unsupported_without_extension": list(UNSUPPORTED_WITHOUT_XLLM_EXTENSION),
        "fidelity_limitations": list(FIDELITY_LIMITATIONS),
        "claim": (
            "Formula-level agreement is necessary but not sufficient for "
            "pretrained fidelity; upstream module execution is preferred when "
            "accessible; self-consistency is excluded as independent evidence."
        ),
        "ok": formula_ok,
    }
