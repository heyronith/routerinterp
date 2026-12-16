"""NRC VAD Lexicon v2.1 verification and mapping helpers (T009-B-R1).

The lexicon itself is not redistributed. Local copies, when downloaded for
checksum verification, remain under gitignored data/raw/nrc-vad/.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

from routerinterp.datasets.paths import repo_root

OFFICIAL_PAGE = "https://saifmohammad.com/WebPages/nrc-vad.html"
OFFICIAL_ZIP_URL = (
    "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip"
)
VERSION = "2.1"
RELEASED = "March 2025"
AUTHOR = "Saif M. Mohammad"
ORGANIZATION = "National Research Council Canada"
LICENSE = (
    "Non-commercial research and educational use only; commercial use "
    "requires contacting the author. No redistribution."
)
CITATIONS = [
    (
        "Mohammad, Saif M. 2025. NRC VAD Lexicon v2: Norms for Valence, "
        "Arousal, and Dominance for over 55k English Terms. "
        "arXiv:2503.23547."
    ),
    (
        "Mohammad, Saif M. 2018. Obtaining Reliable Human Ratings of "
        "Valence, Arousal, and Dominance for 20,000 English Words. ACL."
    ),
]
SCORE_RANGE = (-1.0, 1.0)
# Paper Table 1 reports 55,001 terms. The v2.1 README states that about 200
# identity, slur, and taboo terms were removed from the distributed lexicon.
PAPER_V21_TOTAL = 55001
PAPER_V21_UNIGRAMS = 44928
PAPER_V21_MWE = 10073
EXPECTED_ZIP_SHA256 = (
    "8bcd04831ffda149f683f8d3091c76a3aee138ee3aa1924b67b50b9416d37df0"
)
EXPECTED_LEXICON_SHA256 = (
    "42c718817fc91d5c133581b24b0bb31d2b14a0b16edb19bc6ce6ab70343e5a45"
)
EXPECTED_README_SHA256 = (
    "aa04e42bbda4b3069a2802ff72fcce227df0885c3122c2954f327ebe4414bbff"
)
EXPECTED_UNIGRAM_SHA256 = (
    "71518ac0e3cea299b43714190b4fc3ec55acf4302eb04b9c36d148aaffbe9d81"
)
EXPECTED_MWE_SHA256 = (
    "3b356929a63374f1a5b86c15c88fc5887e966ee1681313a2e88e8db3fd37a31e"
)
EXPECTED_DISTRIBUTED_UNIGRAMS = 44728
EXPECTED_DISTRIBUTED_MWE = 10073
EXPECTED_DISTRIBUTED_TOTAL = 54801


def nrc_vad_root() -> Path:
    return repo_root() / "data" / "raw" / "nrc-vad"


def zip_path() -> Path:
    return nrc_vad_root() / "NRC-VAD-Lexicon-v2.1.zip"


def extracted_root() -> Path:
    return nrc_vad_root() / "extracted" / "NRC-VAD-Lexicon-v2.1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_local_lexicon(*, download: bool = True) -> Path:
    root = nrc_vad_root()
    root.mkdir(parents=True, exist_ok=True)
    archive = zip_path()
    if not archive.is_file():
        if not download:
            raise FileNotFoundError("NRC VAD v2.1 zip is not present locally")
        urlretrieve(OFFICIAL_ZIP_URL, archive)
    extract_dir = nrc_vad_root() / "extracted"
    lexicon = extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"
    if not lexicon.is_file():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extract_dir)
    return lexicon


def parse_lexicon(path: Path) -> dict[str, tuple[float, float, float]]:
    rows: dict[str, tuple[float, float, float]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].casefold().startswith("term"):
        raise RuntimeError("lexicon header is not the v2.1 term header")
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            raise RuntimeError(f"malformed lexicon row: {line[:80]}")
        valence = float(parts[1])
        arousal = float(parts[2])
        dominance = float(parts[3])
        for value in (valence, arousal, dominance):
            if value < SCORE_RANGE[0] or value > SCORE_RANGE[1]:
                raise RuntimeError("score outside documented [-1, 1] range")
        rows[parts[0]] = (valence, arousal, dominance)
    return rows


def parse_readme_version(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    version = ""
    released = ""
    for line in text.splitlines():
        if line.startswith("Version:"):
            version = line.split(":", 1)[1].strip()
        if line.startswith("Released:"):
            released = line.split(":", 1)[1].strip()
    return {"version": version, "released": released, "text": text}


def verify_local_lexicon(*, download: bool = True) -> dict[str, Any]:
    lexicon_path = ensure_local_lexicon(download=download)
    archive = zip_path()
    readme = extracted_root() / "README.txt"
    unigrams = extracted_root() / "Unigrams" / "unigrams-NRC-VAD-Lexicon-v2.1.txt"
    mwe = extracted_root() / "MWE" / "mwe-NRC-VAD-Lexicon-v2.1.txt"
    zip_sha = _sha256_file(archive)
    lex_sha = _sha256_file(lexicon_path)
    readme_sha = _sha256_file(readme)
    uni_sha = _sha256_file(unigrams)
    mwe_sha = _sha256_file(mwe)
    readme_meta = parse_readme_version(readme)
    combined = parse_lexicon(lexicon_path)
    uni_rows = parse_lexicon(unigrams)
    mwe_rows = parse_lexicon(mwe)
    license_ok = (
        "non-commercial" in readme_meta["text"].casefold()
        and "do not redistribute" in readme_meta["text"].casefold()
    )
    version_ok = (
        readme_meta["version"] == VERSION and readme_meta["released"] == RELEASED
    )
    checksum_ok = (
        zip_sha == EXPECTED_ZIP_SHA256
        and lex_sha == EXPECTED_LEXICON_SHA256
        and readme_sha == EXPECTED_README_SHA256
        and uni_sha == EXPECTED_UNIGRAM_SHA256
        and mwe_sha == EXPECTED_MWE_SHA256
    )
    counts_ok = (
        len(uni_rows) == EXPECTED_DISTRIBUTED_UNIGRAMS
        and len(mwe_rows) == EXPECTED_DISTRIBUTED_MWE
        and len(combined) == EXPECTED_DISTRIBUTED_TOTAL
    )
    return {
        "ok": bool(license_ok and version_ok and checksum_ok and counts_ok),
        "version": VERSION,
        "released": RELEASED,
        "homepage": OFFICIAL_PAGE,
        "download_url": OFFICIAL_ZIP_URL,
        "author": AUTHOR,
        "organization": ORGANIZATION,
        "license": LICENSE,
        "citations": CITATIONS,
        "score_range": list(SCORE_RANGE),
        "no_redistribution": True,
        "lexicon_committed": False,
        "paper_counts": {
            "total": PAPER_V21_TOTAL,
            "unigrams": PAPER_V21_UNIGRAMS,
            "mwe": PAPER_V21_MWE,
        },
        "distributed_counts": {
            "total": len(combined),
            "unigrams": len(uni_rows),
            "mwe": len(mwe_rows),
        },
        "readme_notes_removed_identity_slur_taboo_terms": True,
        "checksums": {
            "zip_sha256": zip_sha,
            "lexicon_sha256": lex_sha,
            "readme_sha256": readme_sha,
            "unigrams_sha256": uni_sha,
            "mwe_sha256": mwe_sha,
            "match_recorded_official_download": checksum_ok,
        },
        "license_verified_from_readme": license_ok,
        "version_verified_from_readme": version_ok,
        "attribution": (
            "NRC Valence, Arousal, and Dominance Lexicon v2.1, created by "
            "Saif M. Mohammad at the National Research Council Canada. "
            f"Homepage: {OFFICIAL_PAGE}"
        ),
    }


def lookup_term(
    term: str, lexicon: dict[str, tuple[float, float, float]]
) -> tuple[float, float, float] | None:
    return lexicon.get(term) or lexicon.get(term.casefold())


def map_tokens_mwe_first(
    tokens: list[str], lexicon: dict[str, tuple[float, float, float]]
) -> dict[str, Any]:
    """Greedy longest MWE match, then unigram. Scores stay on [-1, 1]."""
    mwe_terms = sorted(
        (term for term in lexicon if " " in term),
        key=lambda t: (-len(t.split()), t),
    )
    mwe_index = {term: lexicon[term] for term in mwe_terms}
    mapped: list[dict[str, Any]] = []
    i = 0
    lowered = [tok.casefold() for tok in tokens]
    while i < len(tokens):
        matched = False
        for term, scores in mwe_index.items():
            parts = term.split()
            n = len(parts)
            if lowered[i : i + n] == parts:
                mapped.append(
                    {
                        "span": tokens[i : i + n],
                        "term": term,
                        "kind": "mwe",
                        "valence": scores[0],
                        "arousal": scores[1],
                        "dominance": scores[2],
                    }
                )
                i += n
                matched = True
                break
        if matched:
            continue
        scores = lookup_term(lowered[i], lexicon)
        if scores is None:
            mapped.append({"span": [tokens[i]], "term": None, "kind": "unmapped"})
        else:
            mapped.append(
                {
                    "span": [tokens[i]],
                    "term": lowered[i],
                    "kind": "unigram",
                    "valence": scores[0],
                    "arousal": scores[1],
                    "dominance": scores[2],
                }
            )
        i += 1
    scored = [row for row in mapped if row.get("term")]
    coverage = len(scored) / len(mapped) if mapped else None
    def _mean(key: str) -> float | None:
        if not scored:
            return None
        return sum(float(row[key]) for row in scored) / len(scored)

    return {
        "n_spans": len(mapped),
        "n_scored": len(scored),
        "coverage": coverage,
        "mean_valence": _mean("valence"),
        "mean_arousal": _mean("arousal"),
        "mean_dominance": _mean("dominance"),
        "score_range": list(SCORE_RANGE),
        "rescaled_to_unit_interval": False,
        "mapping": "longest_mwe_then_unigram",
        "spans": mapped,
    }


def methodology_record() -> dict[str, Any]:
    return {
        "status": "implemented_for_research_lead_audit",
        "source": "NRC VAD Lexicon v2.1",
        "not_generic_v2_unspecified": True,
        "version": VERSION,
        "released": RELEASED,
        "homepage": OFFICIAL_PAGE,
        "download_url": OFFICIAL_ZIP_URL,
        "license": LICENSE,
        "citations": CITATIONS,
        "attribution_required": True,
        "no_redistribution": True,
        "use": [
            "Tokenize discovery-partition narratives with the pinned tokenizer.",
            "Match longest MWE entries first, then unigrams.",
            "Keep scores on the distributed [-1, 1] scale; do not silently rescale.",
            "Aggregate narrative-level means and coverage.",
            "Use scores only as lexical valence-arousal covariates.",
            "Do not treat lexicon scores as emotion labels or human ratings.",
            "Do not expand the dataset unless a later task authorizes it.",
            "Restrict mapping to discovery narratives for model-development work.",
        ],
        "t010_execution_authorized": False,
    }
