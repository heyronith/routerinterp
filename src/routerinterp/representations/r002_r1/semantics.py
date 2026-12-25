"""Parse prompt-response semantics. Mapping is applied once from the prompt."""

from __future__ import annotations

import re
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.r002_r1.spec import CAPTURE_BOUNDARY

MAPPING_LINE = re.compile(
    r"^-\s+(?P<token>[A-Z0-9]+)\s+means\s+(?P<action>[A-Z]+)\s*$"
)


def parse_response_mapping(prompt: str) -> dict[str, str]:
    if "Response mapping:" not in prompt:
        raise PreflightError("prompt is missing an explicit response mapping")
    block = prompt.split("Response mapping:", 1)[1]
    mapping: dict[str, str] = {}
    for raw in block.splitlines():
        line = raw.strip()
        if not line:
            if mapping:
                break
            continue
        if line.startswith("Decision:"):
            break
        match = MAPPING_LINE.match(line)
        if match is None:
            if mapping:
                break
            continue
        mapping[match.group("token")] = match.group("action")
    if len(mapping) < 2:
        raise PreflightError("prompt response mapping is incomplete")
    return mapping


def capture_prefix(prompt: str) -> str:
    if CAPTURE_BOUNDARY not in prompt:
        raise PreflightError("prompt is missing the state-capture boundary")
    return prompt.split(CAPTURE_BOUNDARY, 1)[0]


def post_capture_suffix(prompt: str) -> str:
    if CAPTURE_BOUNDARY not in prompt:
        raise PreflightError("prompt is missing the state-capture boundary")
    return prompt.split(CAPTURE_BOUNDARY, 1)[1]


def mapped_action_from_prompt(prompt: str, token: str) -> str:
    mapping = parse_response_mapping(prompt)
    if token not in mapping:
        raise PreflightError(f"token {token} is not in the prompt mapping")
    return mapping[token]


def assert_prompt_response_semantics(item: dict[str, Any]) -> None:
    prompt = str(item["prompt"])
    mapping = parse_response_mapping(prompt)
    if mapping != dict(item["response_mapping"]):
        raise PreflightError("prompt mapping differs from recorded mapping")
    token = str(item["correct_label"])
    action = mapped_action_from_prompt(prompt, token)
    if action != item["canonical_action"]:
        raise PreflightError("prompt token does not realize the canonical action")
    if token not in mapping:
        raise PreflightError("correct label is not a declared response token")
    prefix = capture_prefix(prompt)
    suffix = post_capture_suffix(prompt)
    if "Late policy:" in prefix or "Response mapping:" in prefix:
        raise PreflightError("action policy leaked into the capture prefix")
    if "Late policy:" not in suffix or "Response mapping:" not in suffix:
        raise PreflightError("action policy is missing after the capture boundary")
    if item["canonical_action"] not in item["response_space"]:
        raise PreflightError("canonical action is outside the declared space")
