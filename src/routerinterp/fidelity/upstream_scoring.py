"""Verify local scoring against pinned upstream evaluator source (T005-S2-F-R1).

Pins: xLLM-Loop ``755c7b3a91081fe0f83500eabd53bd2490b8b745``.
R1 requires successful fetch **and** exact content digest match — retrieval or
string presence alone is insufficient.
"""

from __future__ import annotations

import hashlib
import inspect
import re
from typing import Any

from routerinterp.fidelity import frozen_expert, hellaswag, scoring
from routerinterp.fidelity.targets import (
    ARC_EASY_FROZEN_DELTA_PP,
    HELLASWAG_PUBLISHED_ACC_PP,
)

XLLM_COMMIT = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
UPSTREAM_URLS = {
    "hellaswag.py": (
        f"https://raw.githubusercontent.com/ifm-ai/xllm-loop/{XLLM_COMMIT}/"
        "xllm/paper_part1/tasks/hellaswag.py"
    ),
    "arc.py": (
        f"https://raw.githubusercontent.com/ifm-ai/xllm-loop/{XLLM_COMMIT}/"
        "xllm/paper_part1/tasks/arc.py"
    ),
    "base.py": (
        f"https://raw.githubusercontent.com/ifm-ai/xllm-loop/{XLLM_COMMIT}/"
        "xllm/paper_part1/tasks/base.py"
    ),
    "eval_protocol.py": (
        f"https://raw.githubusercontent.com/ifm-ai/xllm-loop/{XLLM_COMMIT}/"
        "xllm/paper_part1/eval_protocol.py"
    ),
}

# Exact SHA-256 of upstream sources at XLLM_COMMIT (bytes as served by GitHub).
PINNED_UPSTREAM_SHA256 = {
    "hellaswag.py": (
        "36e8f44e8aba539210c2e04e5b627337bba4e65821deb113575478068c782fdf"
    ),
    "arc.py": "568f594a6dadf21f9cabe364ba7f6ece30e9074ba6e16ed3a1a2e246288f879d",
    "base.py": "beb3babf56beff5a2ba3106d265bfc643a7465253f65278dccd52856fd16e241",
    "eval_protocol.py": (
        "4d4447e27e5cebffee2b22c15ee08d45636d60dd542167dd00799c2b6ddf0082"
    ),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fetch_upstream(name: str) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    url = UPSTREAM_URLS[name]
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310
            raw = resp.read()
        digest = _sha256_bytes(raw)
        pinned = PINNED_UPSTREAM_SHA256[name]
        return {
            "ok": digest == pinned,
            "fetched": True,
            "url": url,
            "sha256": digest,
            "pinned_sha256": pinned,
            "digest_match": digest == pinned,
            "n_bytes": len(raw),
            "body": raw.decode("utf-8"),
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "ok": False,
            "fetched": False,
            "url": url,
            "error": f"{type(exc).__name__}: {exc}",
            "pinned_sha256": PINNED_UPSTREAM_SHA256[name],
            "digest_match": False,
            "body": None,
        }


def _semantic_from_upstream_bodies(bodies: dict[str, str]) -> list[dict[str, Any]]:
    """Require upstream source text, not local re-derivation alone."""
    checks: list[dict[str, Any]] = []
    hs = bodies.get("hellaswag.py", "")
    arc = bodies.get("arc.py", "")
    base = bodies.get("base.py", "")
    proto = bodies.get("eval_protocol.py", "")

    # HellaSwag preprocess body must match local behavior on a probe.
    m = re.search(
        r"def preprocess\(self, text\):(.*?)(?=\n    def |\nclass |\Z)",
        hs,
        flags=re.S,
    )
    checks.append(
        {
            "id": "upstream_hellaswag_preprocess_present",
            "ok": m is not None and "[title]" in (m.group(1) if m else ""),
            "requires_digest_match": True,
        }
    )
    # Local preprocess must agree with upstream algorithm applied in-process.
    sample = " Foo [title] bar [x]  baz "
    local = hellaswag.hellaswag_preprocess(sample)
    text = sample.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    checks.append(
        {
            "id": "hellaswag_preprocess_matches_upstream_algorithm",
            "ok": local == text,
            "local": local,
            "upstream_algorithm": text,
        }
    )
    checks.append(
        {
            "id": "upstream_hellaswag_max_text_len_256",
            "ok": "max_text_len = 256" in hs,
            "requires_digest_match": True,
        }
    )
    checks.append(
        {
            "id": "upstream_eval_protocol_hellaswag_acc_10042",
            "ok": (
                'TaskSpec("hellaswag", "acc", 256, None, 10_042)' in proto
                or 'TaskSpec("hellaswag", "acc", 256, None, 10042)' in proto
            ),
            "requires_digest_match": True,
        }
    )
    checks.append(
        {
            "id": "upstream_choice_task_acc_uses_nll_min",
            "ok": "nll.min" in base and '"acc"' in base,
            "requires_digest_match": True,
        }
    )
    checks.append(
        {
            "id": "local_scoring_uses_argmin_nll",
            "ok": "argmin" in inspect.getsource(scoring.accuracy_from_choice_nll),
        }
    )
    checks.append(
        {
            "id": "upstream_arc_get_context",
            "ok": "def get_context" in arc and "Question:" in arc,
            "requires_digest_match": True,
        }
    )
    q = "What happens?"
    ctx = frozen_expert.arc_easy_context({"question": q, "choices": {}, "label": "A"})
    checks.append(
        {
            "id": "arc_context_matches_upstream_get_context",
            "ok": ctx == f"Question: {q}\nAnswer:",
        }
    )
    checks.append(
        {
            "id": "hellaswag_metric_and_cardinality",
            "ok": hellaswag.HELLASWAG_METRIC == "acc"
            and hellaswag.HELLASWAG_N_FULL == 10042
            and hellaswag.HELLASWAG_MAX_TEXT_LEN == 256,
        }
    )
    checks.append(
        {
            "id": "published_targets_locked",
            "ok": HELLASWAG_PUBLISHED_ACC_PP == 55.10
            and ARC_EASY_FROZEN_DELTA_PP == -9.6,
        }
    )
    return checks


def verify_upstream_scoring(*, fetch_remote: bool = True) -> dict[str, Any]:
    """Require fetch + pinned digest match + semantic agreement with local scorers."""
    if not fetch_remote:
        return {
            "task_id": "T005-S2-F-R1-UPSTREAM-SCORE",
            "ok": False,
            "error": "fetch_remote=False rejected; R1 requires actual upstream source",
        }
    fetches: dict[str, Any] = {}
    bodies: dict[str, str] = {}
    for name in PINNED_UPSTREAM_SHA256:
        got = _fetch_upstream(name)
        body = got.pop("body", None)
        fetches[name] = got
        if isinstance(body, str) and got.get("digest_match"):
            bodies[name] = body

    digests_ok = all(bool(v.get("digest_match")) for v in fetches.values())
    fetched_ok = all(bool(v.get("fetched")) for v in fetches.values())
    semantic = _semantic_from_upstream_bodies(bodies) if digests_ok else []
    # If digests failed, still run local algorithm checks but mark overall fail.
    if not digests_ok:
        semantic = _semantic_from_upstream_bodies({})
        for c in semantic:
            if c.get("requires_digest_match"):
                c["ok"] = False
                c["blocked_by"] = "upstream_digest_mismatch_or_fetch_failure"
    semantic_ok = all(bool(c["ok"]) for c in semantic) if semantic else False
    return {
        "task_id": "T005-S2-F-R1-UPSTREAM-SCORE",
        "xllm_commit": XLLM_COMMIT,
        "upstream_urls": UPSTREAM_URLS,
        "pinned_sha256": PINNED_UPSTREAM_SHA256,
        "fetches": fetches,
        "all_fetched": fetched_ok,
        "all_digests_match": digests_ok,
        "semantic_checks": semantic,
        "ok": fetched_ok and digests_ok and semantic_ok,
        "note": (
            "R1 requires actual upstream bytes at the pinned commit with exact "
            "SHA-256 match; string-presence-only checks are insufficient."
        ),
    }
