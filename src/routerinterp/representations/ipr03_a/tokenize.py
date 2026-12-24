"""BOS/no-EOS tokenization for the exploratory Path-C worker."""

from __future__ import annotations

from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.spec import SPECIAL_TOKEN_POLICY_LOCK
from routerinterp.representations.runtime import assert_special_token_policy
from routerinterp.representations.tokenize import tokenize_narrative


def tokenize_pilot_prompt(
    text: str,
    tokenizer: Any,
    *,
    max_positions: int,
    pretrained: bool,
    tokenizer_id: str = "pinned_huginn",
) -> dict[str, Any]:
    policy = SPECIAL_TOKEN_POLICY_LOCK if pretrained else "cpu_fixture_char"
    tokenized = tokenize_narrative(
        text,
        tokenizer,
        max_positions=int(max_positions),
        tokenizer_id=tokenizer_id,
        special_token_policy=policy,
        add_bos=True if pretrained else False,
        add_eos=False,
        add_special_tokens=True if pretrained else False,
    )
    specials = assert_special_token_policy(
        tokenized.token_ids,
        tokenizer=tokenizer,
        pretrained=pretrained,
    )
    if pretrained and (
        tokenized.add_bos is not True or tokenized.add_eos is not False
    ):
        raise PreflightError("pilot tokenization violated the BOS/no-EOS policy")
    if tokenized.last_token_index != tokenized.n_tokens - 1:
        raise PreflightError("last story token is not the final token")
    return {
        "token_ids": list(tokenized.token_ids),
        "n_tokens": tokenized.n_tokens,
        "last_token_index": tokenized.last_token_index,
        "tokenization": tokenized.as_dict(),
        "specials": specials,
        "token_policy": "last_story_token",
    }
