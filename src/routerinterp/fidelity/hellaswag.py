"""Pinned native HellaSwag evaluation protocol (T005-S2-A preparation).

Mirrors xLLM Part I native scoring at commit ``755c7b3…``
(``paper_part1/tasks/hellaswag.py`` + ``eval_protocol.py``). Preparation only —
does not download the dataset or run inference.
"""

from __future__ import annotations

from typing import Any

from routerinterp.models.pins import load_huginn_pins

# Pinned protocol constants from docs/MINIMAL_PYTORCH_RUNTIME.md §5.2 B1.
HELLASWAG_SPLIT = "validation"
HELLASWAG_SHOTS = 0
HELLASWAG_MAX_TEXT_LEN = 256
HELLASWAG_N_FULL = 10042
HELLASWAG_METRIC = "acc"
HELLASWAG_SCORING = "part1_native_continuation_likelihood"
XLLM_TASK_PATH = "paper_part1/tasks/hellaswag.py"
XLLM_PROTOCOL_PATH = "paper_part1/eval_protocol.py"
XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"

# Staged subset sizes for spend-controlled evaluation (not acceptance bars).
HELLASWAG_STAGES: tuple[int, ...] = (100, 1000, HELLASWAG_N_FULL)


def hellaswag_native_protocol() -> dict[str, Any]:
    """Return the locked HellaSwag protocol description (no I/O / no spend)."""
    pins = load_huginn_pins()
    return {
        "task_id": "T005-S2-A-B1",
        "benchmark": "HellaSwag",
        "split": HELLASWAG_SPLIT,
        "shots": HELLASWAG_SHOTS,
        "metric": HELLASWAG_METRIC,
        "scoring": HELLASWAG_SCORING,
        "max_text_len": HELLASWAG_MAX_TEXT_LEN,
        "n_full": HELLASWAG_N_FULL,
        "stages": list(HELLASWAG_STAGES),
        "batch_size": 1,
        "dtype": "bfloat16",
        "gpu": "L40S",
        "tokenizer": "checkpoint_native",
        "chat_template": None,
        "xllm_pin": {
            "code_commit": XLLM_COMMIT,
            "task_module": XLLM_TASK_PATH,
            "eval_protocol": XLLM_PROTOCOL_PATH,
        },
        "model_pins": {
            "hub_id": pins.hub_id,
            "hub_revision": pins.hub_revision,
            "manifest_sha256": pins.manifest_sha256,
        },
        "published_target": {
            "source": (
                "IFM model card / Part I paper (arXiv 2610.23036) "
                "HellaSwag val 0-shot acc under native protocol"
            ),
            "value": None,
            "value_status": "must_lock_from_pinned_citation_before_execution",
            "absolute_tolerance_pp": 1.0,
            "note": (
                "Target accuracy must be frozen from a pinned citation before "
                "any paid HellaSwag run. Tolerance is ±1.0 percentage points "
                "absolute vs that locked target."
            ),
        },
        "prohibitions": [
            "Do not use a different tokenizer or chat template",
            "Do not silently truncate below max_text_len protocol",
            "Do not treat published score alone as numerical fidelity",
            "Do not download the dataset in T005-S2-A",
        ],
        "executed": False,
        "dataset_downloaded": False,
    }
