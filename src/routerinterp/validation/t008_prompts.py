"""Preregistered 32-prompt natural-text campaign catalog (T008-A-R1).

Eight distinct prompts per sequence-length bin {32, 64, 128, 256}.
Independent of the sealed scientific affect dataset.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.tokenizer_prompts import (
    ensure_pinned_tokenizer,
    truncate_to_bin,
)
from routerinterp.runtime.tokenizer import CheckpointTokenizer
from routerinterp.validation.t008_preregistration import (
    N_PROMPTS,
    SEQ_BINS,
    STUDY_SEED,
)

PROMPTS_PER_BIN = 8
assert N_PROMPTS == PROMPTS_PER_BIN * len(SEQ_BINS)

# Committed catalog pin from T008-A-R1 archive (do not silently retarget).
COMMITTED_PROMPT_CATALOG_SHA256 = (
    "054f062c9f28cc95b8ec1014caf5c57bd222b1552dea87619af28ccdf0277082"
)
COMMITTED_CATALOG_EVIDENCE = Path(
    "execution_records/t008_a_r1/prompt_catalog.json"
)

# Diverse natural-English source paragraphs (not sealed scientific dataset).
_NATURAL_CORPUS: tuple[str, ...] = (
    "The quiet harbor reflected the late afternoon light as fishermen mended "
    "their nets and talked about weather patterns along the coast. Children "
    "collected shells near the wooden pier while gulls circled above the market "
    "stalls selling fruit, bread, and fresh fish from the morning catch.",
    "Scientists carefully documented each observation in their field notes, "
    "comparing measurements across seasons and writing clear summaries so that "
    "later teams could reproduce the study without ambiguity or missing steps.",
    "In the library reading room, sunlight filtered through tall windows onto "
    "oak tables stacked with notebooks, maps, and annotated volumes from distant "
    "archives that scholars revisited whenever a citation needed verification.",
    "The mountain trail climbed through pine forests into open meadows where "
    "wildflowers marked the edges of ancient stone walls. Hikers paused at a "
    "ridge overlook to watch clouds drift across the valley below.",
    "A small ferry crossed the channel every hour, carrying workers and visitors "
    "between the island villages and the mainland town square where bakers opened "
    "early and the weekly market filled the plaza with color and conversation.",
    "Engineers reviewed the blueprint revisions line by line, checking tolerances "
    "against the material specifications and noting every change so fabrication "
    "shops would not invent improvisations that compromised structural safety.",
    "The orchard rows stretched toward the river, heavy with late summer fruit. "
    "Pickers moved steadily between the trees, filling wooden crates that wagons "
    "hauled to the packing house before evening dew settled on the leaves.",
    "Musicians rehearsed the slow movement in a drafty hall, balancing dynamics "
    "so the melody remained clear above the lower strings while the conductor "
    "shaped phrases with careful cues and patient repetition.",
    "Along the coastal road, cyclists stopped at overlooks to photograph cliffs "
    "and seabirds nesting in the crevices. Wind off the water carried salt and "
    "the distant sound of a foghorn marking the entrance to the bay.",
    "Teachers prepared classroom materials the evening before, arranging examples "
    "that would help students connect abstract definitions with concrete problems "
    "drawn from everyday measurement, cooking, and travel planning.",
    "The river flooded the low meadows after heavy rain, leaving silt across the "
    "footpaths. Rangers posted notices and redirected hikers onto higher trails "
    "until water levels fell and bridges could be inspected safely.",
    "Photographers waited for the brief interval when the light softened behind "
    "the ridge, adjusting exposure and composition so the stone towers and the "
    "surrounding forest would appear with balanced contrast in the final print.",
    "Market vendors arranged spices in neat rows of glass jars, labeling origins "
    "and harvest dates. Customers asked careful questions about flavor pairs and "
    "left with small paper packets tied with simple string.",
    "Astronomers logged telescope settings and sky conditions for each exposure, "
    "knowing that later analysis would fail if the provenance of calibration "
    "frames were incomplete or if timing notes were rounded carelessly.",
    "The workshop smelled of cedar shavings as carpenters fitted dovetail joints "
    "by hand. Each board was marked before cutting so the grain would run true "
    "through the finished cabinet doors and drawer fronts.",
    "Travelers described the railway journey across the plains, recalling stations "
    "where steam rose in the cold morning air and conductors checked tickets with "
    "practiced speed before the train resumed its long westward schedule.",
    "Gardeners turned the soil after the last frost, planting early greens and "
    "staking tomato cages while bees began to visit the first blossoms along the "
    "fence that separated the beds from the gravel path.",
    "Journalists interviewed residents about the bridge repair schedule, recording "
    "quotes carefully and verifying dates against municipal notices so the article "
    "would not invent timelines that public records contradicted.",
    "The desert trail crossed dry washes and low ridges where lizards darted into "
    "shade. Water bottles were rationed and maps checked at every cairn so the "
    "group would not miss the turn toward the spring.",
    "Chefs tasted successive reductions, adjusting salt and acidity until the sauce "
    "held a clear finish. Prep lists hung by the pass, each station responsible "
    "for mise en place that would survive a busy service without shortcuts.",
    "Students debated the meaning of a short poem, citing lines rather than "
    "impressions and returning to the text whenever an interpretation drifted "
    "away from what the verses actually said.",
    "Sailors reefed the mainsail as the wind rose, checking lines and winches "
    "before the squall line reached the outer marker. Radio reports listed sea "
    "states and visibility for nearby harbors seeking shelter.",
    "Archivists reboxed brittle letters, inserting acid-free folders and updating "
    "catalog entries with dates, correspondents, and physical condition notes that "
    "future researchers could trust without opening every folder.",
    "The city park fountain restarted after winter maintenance, sending arcs of "
    "water into the afternoon light while children raced along the paths and "
    "parents watched from benches beneath newly leafed trees.",
    "Miners described the shift change rituals that kept equipment logs accurate, "
    "emphasizing that missing entries created hazards for the next crew entering "
    "the same tunnels hours later under different conditions.",
    "Potters centered clay on the wheel with steady pressure, raising walls in "
    "even thickness and marking each piece with a maker stamp before the first "
    "firing that would reveal whether the form survived drying intact.",
    "Cartographers updated trail maps after survey crews returned, aligning GPS "
    "tracks with older landmarks and noting washouts that made prior editions "
    "misleading for anyone planning overnight routes.",
    "Nurses reviewed medication schedules at the start of each shift, confirming "
    "doses against charts and clarifying ambiguities before administration rather "
    "than improvising when a notation was incomplete.",
    "The bakery opened before dawn, shaping loaves and scoring crusts while the "
    "ovens reached temperature. Regular customers arrived as the first batch "
    "cooled on wooden racks near the front window.",
    "Geologists sketched outcrops in waterproof notebooks, recording orientations "
    "and sample numbers so laboratory analyses could be traced back to the exact "
    "beds exposed along the road cut.",
    "Chess players annotated games after the tournament, marking critical "
    "positions and alternative lines so later study would not rely on memory "
    "alone when reconstructing why an endgame turned.",
    "The ferry terminal announcement listed delays caused by fog, asking "
    "passengers to remain near the boarding gates. Vendors sold coffee and "
    "newspapers while crews waited for visibility to improve enough to depart.",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_token_ids(token_ids: list[int]) -> str:
    payload = ",".join(str(int(x)) for x in token_ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _candidate_texts() -> list[str]:
    """Expand corpus into many distinct natural-text candidates.

    Longer concatenations are required so bins 128 and 256 can be filled
    after BOS tokenization without touching the sealed scientific dataset.
    """
    out: list[str] = []
    n = len(_NATURAL_CORPUS)
    for i, base in enumerate(_NATURAL_CORPUS):
        out.append(base)
        partner = _NATURAL_CORPUS[(i + 7) % n]
        out.append(f"{base} {partner}")
        out.append(f"{partner} Meanwhile, {base}")
        # Triple / quadruple packs for long sequence bins.
        a = _NATURAL_CORPUS[(i + 3) % n]
        b = _NATURAL_CORPUS[(i + 11) % n]
        c = _NATURAL_CORPUS[(i + 19) % n]
        out.append(f"{base} {a} {b}")
        out.append(f"{base} {partner} {a} {b}")
        out.append(f"{base} {a} {b} {c} Additionally, {partner}")
        long_pack = " ".join(
            _NATURAL_CORPUS[(i + k) % n] for k in (0, 5, 10, 15, 20, 25)
        )
        out.append(long_pack)
        out.append(
            f"{long_pack} {_NATURAL_CORPUS[(i + 2) % n]} "
            f"{_NATURAL_CORPUS[(i + 8) % n]}"
        )
        out.append(
            " ".join(_NATURAL_CORPUS[(i + k) % n] for k in range(0, 10, 1))
        )
    return out


def build_prompt_catalog(
    *,
    tokenizer: CheckpointTokenizer | None = None,
    seed: int = STUDY_SEED,
    n_per_bin: int = PROMPTS_PER_BIN,
    bins: tuple[int, ...] = SEQ_BINS,
) -> dict[str, Any]:
    """Select eight distinct prompts per bin; archive identities and token hashes."""
    tok = tokenizer or ensure_pinned_tokenizer()
    candidates = _candidate_texts()
    # Deterministic order by hash(seed, text).
    ordered = sorted(
        candidates,
        key=lambda t: hashlib.sha256(f"{seed}:{t}".encode()).hexdigest(),
    )
    selected: list[dict[str, Any]] = []
    used_source_hashes: set[str] = set()
    used_decoded_hashes: set[str] = set()
    used_token_hashes: set[str] = set()
    coverage: dict[int, int] = {b: 0 for b in bins}

    # Prefer longer bins first so scarce long candidates are not consumed by
    # short-bin truncation collisions.
    fill_order = tuple(sorted(bins, reverse=True))

    for text in ordered:
        text_hash = _sha256_text(text)
        if text_hash in used_source_hashes:
            continue
        n_tok = len(tok.encode(text, add_bos=True, add_eos=False))
        for bin_len in fill_order:
            if coverage[bin_len] >= n_per_bin:
                continue
            if n_tok < bin_len:
                continue
            decoded, token_ids, n_ids = truncate_to_bin(tok, text, bin_len)
            if n_ids != bin_len:
                continue
            decoded_hash = _sha256_text(decoded)
            tok_hash = _sha256_token_ids(token_ids)
            if decoded_hash in used_decoded_hashes or tok_hash in used_token_hashes:
                continue
            prompt_id = f"t008-p{len(selected):02d}-bin{bin_len}"
            entry = {
                "prompt_id": prompt_id,
                "seq_bin": int(bin_len),
                "n_tokens": int(n_ids),
                "text": decoded,
                "text_sha256": decoded_hash,
                "source_text_sha256": text_hash,
                "token_ids_sha256": tok_hash,
                "token_ids": [int(x) for x in token_ids],
                "seed": int(seed),
            }
            selected.append(entry)
            used_source_hashes.add(text_hash)
            used_decoded_hashes.add(decoded_hash)
            used_token_hashes.add(tok_hash)
            coverage[bin_len] += 1
            break
        if all(coverage[b] >= n_per_bin for b in bins):
            break

    if len(selected) != n_per_bin * len(bins):
        raise RuntimeError(
            f"prompt catalog incomplete: got {len(selected)} "
            f"(coverage={coverage}); need {n_per_bin} per bin"
        )
    if any(coverage[b] != n_per_bin for b in bins):
        raise RuntimeError(f"uneven bin coverage: {coverage}")

    # Distinctness gates.
    ids = [p["prompt_id"] for p in selected]
    text_hashes = [p["text_sha256"] for p in selected]
    tok_hashes = [p["token_ids_sha256"] for p in selected]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate prompt_id")
    if len(set(text_hashes)) != len(text_hashes):
        raise RuntimeError("duplicate text_sha256 among selected prompts")
    if len(set(tok_hashes)) != len(tok_hashes):
        raise RuntimeError("duplicate token_ids_sha256 among selected prompts")

    catalog = {
        "catalog_id": "T008-32-prompt-natural-text-v1",
        "seed": int(seed),
        "n_prompts": len(selected),
        "prompts_per_bin": int(n_per_bin),
        "seq_bins": list(bins),
        "coverage": {str(k): int(v) for k, v in coverage.items()},
        "scientific_dataset_access": False,
        "sealed_affect_dataset": False,
        "tokenizer_vocab_size": int(tok.vocab_size),
        "prompts": selected,
        "catalog_sha256": None,
        "ok": True,
    }
    body = {k: v for k, v in catalog.items() if k != "catalog_sha256"}
    catalog["catalog_sha256"] = _sha256_text(
        json.dumps(body, sort_keys=True, ensure_ascii=True)
    )
    return catalog


def archive_prompt_catalog(
    out_dir: Path | None = None,
    *,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write prompt identities and token hashes under the prepare evidence dir."""
    out = out_dir or (repo_root() / "execution_records" / "t008_a_r2")
    out.mkdir(parents=True, exist_ok=True)
    cat = catalog or build_prompt_catalog()
    path = out / "prompt_catalog.json"
    # Archive without embedding full token_ids in the slim identity file.
    slim_prompts = [
        {
            "prompt_id": p["prompt_id"],
            "seq_bin": p["seq_bin"],
            "n_tokens": p["n_tokens"],
            "text_sha256": p["text_sha256"],
            "source_text_sha256": p["source_text_sha256"],
            "token_ids_sha256": p["token_ids_sha256"],
            "text": p["text"],
            "seed": p["seed"],
        }
        for p in cat["prompts"]
    ]
    slim = {
        **{k: v for k, v in cat.items() if k != "prompts"},
        "prompts": slim_prompts,
    }
    path.write_text(
        json.dumps(slim, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    full_path = out / "prompt_catalog_with_token_ids.json"
    full_path.write_text(
        json.dumps(cat, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "path": str(path),
        "full_path": str(full_path),
        "catalog_sha256": cat["catalog_sha256"],
        "n_prompts": cat["n_prompts"],
        "coverage": cat["coverage"],
    }


def committed_catalog_sha256() -> str:
    """Return the committed catalog SHA-256; prefer archived evidence when present."""
    evidence = repo_root() / COMMITTED_CATALOG_EVIDENCE
    if evidence.is_file():
        archived = json.loads(evidence.read_text(encoding="utf-8"))
        sha = archived.get("catalog_sha256")
        if isinstance(sha, str) and len(sha) == 64:
            if sha != COMMITTED_PROMPT_CATALOG_SHA256:
                raise RuntimeError(
                    "archived prompt catalog SHA-256 drifted from the pinned "
                    f"commit value {COMMITTED_PROMPT_CATALOG_SHA256}"
                )
            return sha
    return COMMITTED_PROMPT_CATALOG_SHA256


def verify_catalog_against_committed(
    catalog: dict[str, Any],
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail closed unless the live/remote catalog matches the committed SHA-256."""
    expected = expected_sha256 or committed_catalog_sha256()
    live = catalog.get("catalog_sha256")
    errors: list[str] = []
    if not isinstance(live, str) or len(live) != 64:
        errors.append("live catalog missing catalog_sha256")
    elif live != expected:
        errors.append(
            f"catalog_sha256 {live!r} != committed {expected!r}"
        )
    if int(catalog.get("n_prompts") or 0) != N_PROMPTS:
        errors.append("n_prompts mismatch vs committed 32-prompt catalog")
    return {
        "ok": not errors,
        "errors": errors,
        "live_catalog_sha256": live,
        "committed_catalog_sha256": expected,
        "verified_before_scoring": True,
    }


def tokens_for_prompt(
    prompt: dict[str, Any],
    *,
    device: Any = None,
) -> Any:
    """Materialize a B=1 LongTensor from a catalog prompt entry."""
    import torch

    ids = prompt["token_ids"]
    t = torch.tensor([ids], dtype=torch.long, device=device)
    return t
