"""T005-B-R4: local investigation artifacts and budget reconciliation checks."""

from __future__ import annotations

import json
from pathlib import Path


def test_r4_investigation_document_exists() -> None:
    path = Path("tasks/T005-B-R4.md")
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "aw920h/flash-attn-3-wheels" in text
    assert "e2743ab5b3803bb672b16437ba98a3b1d4576c50" in text
    assert "FLASH_ATTENTION_DISABLE_SM80" in text
    assert "Image.run_function" in text
    assert "1.726469" in text or "1.73" in text
    assert "T006" in text


def test_r4_budget_reconciliation_numbers() -> None:
    ledger = json.loads(
        Path("execution_records/t005b/ledger_after_r3.json").read_text(encoding="utf-8")
    )
    consumed = float(ledger["consumed_usd"])
    assert abs(consumed - 8.7968414) < 1e-9
    assert "T005-B-image-build-R3" in ledger["consumed"]
    assert "T005-B-gpu-smoke" not in ledger["consumed"]

    campaign = 15.0
    remaining = campaign - consumed
    smoke_reserve = 4.0
    r3_ledger = float(ledger["consumed"]["T005-B-image-build-R3"])
    platform_delta = 1.93
    overage = platform_delta - r3_ledger
    conservative_available = remaining - overage - smoke_reserve
    assert abs(r3_ledger - 1.4533104) < 1e-9
    assert overage > 0.47
    assert conservative_available < 1.73
    assert conservative_available > 1.70


def test_modal_sdk_run_function_supports_bounds() -> None:
    import inspect

    import modal
    from modal import Image

    assert modal.__version__ == "1.7.0"
    sig = inspect.signature(Image.run_function)
    for name in ("timeout", "cpu", "memory", "env", "volumes"):
        assert name in sig.parameters
