"""T005-P: minimal PyTorch runtime specification artifacts ($0)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from routerinterp.models.billing_reconciliation import (
    LEDGER_CONSUMED_USD,
    LEDGER_CONSUMED_USD_POST_R3,
    LEDGER_CONSUMED_USD_POST_R4,
    PREPARED_CAMPAIGN_CAP_USD,
    R4_AUTHORIZATION_CONSUMED_USD,
    R4_PLATFORM_METERED_USD,
    billing_reconciliation,
)
from routerinterp.models.pins import load_huginn_pins


def test_t005p_documents_exist() -> None:
    assert Path("tasks/T005-P.md").is_file()
    assert Path("docs/MINIMAL_PYTORCH_RUNTIME.md").is_file()
    text = Path("tasks/T005-P.md").read_text(encoding="utf-8")
    assert "minimal PyTorch" in text or "Minimal PyTorch" in text
    assert "$18" in text
    assert "4.25055" in text
    assert "0.00001152" in text or "1e-5" in text
    runtime = Path("docs/MINIMAL_PYTORCH_RUNTIME.md").read_text(encoding="utf-8")
    assert "755c7b3a91081fe0f83500eabd53bd2490b8b745" in runtime
    assert "_hashed_normal_state" in runtime
    assert "Appendix C" in runtime
    assert "HellaSwag" in runtime
    assert "moe-ouro-500b" in runtime.lower() or "MoE-Ouro" in runtime


def test_model_toml_runtime_transition() -> None:
    with Path("configs/model.toml").open("rb") as handle:
        cfg = tomllib.load(handle)
    assert cfg["strategy"]["discontinue_custom_fa3_xllm_compile"] is True
    assert cfg["strategy"]["proposed_runtime"] == (
        "minimal_pytorch_safetensors_tokenizers"
    )
    assert (
        cfg["strategy"]["provisional_replication_candidate"]
        == "IFM/LoopedLM-P1-moe-ouro-500b"
    )
    assert cfg["code"]["require_flash_attention_3"] is False
    assert cfg["code"]["stock_xllm_require_flash_attention_3"] is True
    assert cfg["code"]["forbid_custom_cuda_extensions_in_proposed_runtime"] is True
    assert cfg["hardware"]["require_fa3_for_proposed_runtime"] is False
    # Primary pins unchanged.
    assert cfg["primary"]["hub_revision"] == (
        "f1321d5272a11348d5093ad7ab1d310eb9de2e11"
    )
    assert cfg["primary"]["code_commit"] == (
        "755c7b3a91081fe0f83500eabd53bd2490b8b745"
    )
    assert cfg["replication_candidates"]["moe_ouro_500b_hub_revision"] == (
        "f0e9c8af22c10f34ac716c52495ceb00525f3556"
    )


def test_pins_preserve_primary_and_stock_fa3_flag() -> None:
    pins = load_huginn_pins()
    assert pins.hub_id == "IFM/LoopedLM-P1-moe-huginn-500b"
    assert pins.require_flash_attention_3 is True  # stock upstream docs
    assert pins.code_commit == "755c7b3a91081fe0f83500eabd53bd2490b8b745"


def test_budget_reconciliation_post_r4_and_eighteen_ceiling() -> None:
    assert PREPARED_CAMPAIGN_CAP_USD == 18.0
    assert LEDGER_CONSUMED_USD == LEDGER_CONSUMED_USD_POST_R4
    assert LEDGER_CONSUMED_USD_POST_R3 == 8.7968414
    assert R4_AUTHORIZATION_CONSUMED_USD == 4.25055
    assert R4_PLATFORM_METERED_USD == 0.00001152
    recon = billing_reconciliation()
    assert recon["campaign_ceiling_usd"] == 18.0
    assert recon["ledger"]["consumed_usd"] == LEDGER_CONSUMED_USD_POST_R4
    assert (
        recon["ledger"]["r4_authorization_consumed_usd"]
        != recon["ledger"]["r4_platform_metered_usd"]
    )


def test_roadmap_mentions_eighteen_and_t005p() -> None:
    text = Path("ROADMAP.md").read_text(encoding="utf-8")
    assert "$18" in text
    assert "T005-P" in text
    assert "13.05" in text or "13.047" in text
