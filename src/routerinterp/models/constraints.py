"""Parse and classify GPU dependency constraints for image construction."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root

_SPEC_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9_.-]+)\s*(?P<op>==|>=|<=|~=|!=|>|<)?\s*(?P<ver>\S+)?$"
)


def constraints_path() -> Path:
    return repo_root() / "configs" / "gpu_constraints.txt"


def parse_gpu_constraints(path: Path | None = None) -> dict[str, Any]:
    """Classify constraint lines into exact pins vs unresolved specs."""
    target = path or constraints_path()
    text = target.read_text(encoding="utf-8")
    pinned: dict[str, str] = {}
    unresolved: dict[str, str] = {}
    comments: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            comments.append(stripped)
            continue
        line = stripped.split("#", 1)[0].strip()
        if not line:
            continue
        match = _SPEC_RE.match(line)
        if match is None:
            unresolved[line] = "unparsed"
            continue
        name = match.group("name")
        op = match.group("op")
        ver = match.group("ver")
        if op == "==" and ver:
            pinned[name] = ver
        elif op is None and ver is None:
            unresolved[name] = "unpinned"
        else:
            unresolved[f"{name}{op or ''}{ver or ''}"] = "range_or_other"
    return {
        "path": str(target),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "pinned": pinned,
        "unresolved": unresolved,
        "source_comments": comments,
    }


def pip_requirement_lines(parsed: dict[str, Any] | None = None) -> list[str]:
    """Return pip requirement strings suitable for constrained installs."""
    data = parsed or parse_gpu_constraints()
    lines = [f"{name}=={version}" for name, version in sorted(data["pinned"].items())]
    lines.extend(sorted(data["unresolved"].keys()))
    return lines
