"""Frozen deterministic QC for emotion-probes narratives (T009-A)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from routerinterp.datasets.config import (
    AFFECTIVE_CATEGORIES,
    CATEGORY_SOURCE_LABELS,
    load_qc_config,
)
from routerinterp.datasets.normalize import (
    char_ngrams,
    is_printable_narrative,
    jaccard,
    normalize_for_qc,
    normalized_text_hash,
    original_story_hash,
    word_count,
)


@dataclass
class Candidate:
    source_file: str
    source_row_index: int
    original_emotion_label: str
    research_category: str
    topic: str
    story: str
    source_row_hash: str
    text_hash: str
    normalized_hash: str
    n_words: int
    n_chars: int
    include: bool = True
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    perspective: str = "undetermined"
    has_dialogue: bool = False


def _compile_terms(terms: list[str]) -> re.Pattern[str]:
    escaped = sorted({re.escape(t.casefold()) for t in terms}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)", re.IGNORECASE)


class QCEngine:
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_qc_config()
        qc = self.cfg["qc"]
        self.min_words = int(qc["min_words"])
        self.max_words = int(qc["max_words"])
        self.threshold = float(qc["near_duplicate_jaccard_threshold"])
        self.ngram_n = int(qc["near_duplicate_ngram_n"])
        self.n_perm = int(qc["minhash_permutations"])
        self.n_bands = int(qc["lsh_bands"])
        self.n_rows = int(qc["lsh_rows"])
        if self.n_bands * self.n_rows != self.n_perm:
            raise ValueError("LSH bands*rows must equal MinHash permutations")
        self.seed = int(qc["minhash_seed"])
        leak = qc["leak_terms"]
        self.leak_patterns = {
            cat: _compile_terms(list(terms)) for cat, terms in leak.items()
        }
        shared = list(qc["shared_affect_stop_list"]["terms"])
        for terms in leak.values():
            shared.extend(terms)
        self.neutral_pattern = _compile_terms(shared)
        art = qc["synthetic_artifacts"]
        self.generator_phrases = [p.casefold() for p in art["generator_phrases"]]
        self.opening_chars = int(art["opening_chars"])
        self.opening_flag_min = int(art["identical_opening_flag_min_count"])
        self.repeat_exclude_min = int(art["repeated_sentence_exclude_min"])
        rng = np.random.Generator(np.random.PCG64(self.seed))
        # Universal hashing parameters for MinHash.
        self._a = rng.integers(1, 2**31 - 1, size=self.n_perm, dtype=np.int64)
        self._b = rng.integers(0, 2**31 - 1, size=self.n_perm, dtype=np.int64)
        self._prime = np.int64(2147483647)

    def leak_hits(self, category: str, normalized: str) -> list[str]:
        if category == "neutral":
            return sorted(set(self.neutral_pattern.findall(normalized)))
        pattern = self.leak_patterns[category]
        return sorted(set(pattern.findall(normalized)))

    def perspective(self, story: str) -> str:
        tokens = re.findall(r"[A-Za-z']+", story.casefold())
        first_set = {"i", "me", "my", "mine", "myself", "we", "our", "us"}
        first = sum(t in first_set for t in tokens)
        third = sum(
            t in {"he", "she", "they", "him", "her", "his", "their", "them"}
            for t in tokens
        )
        if first == 0 and third == 0:
            return "undetermined"
        if first > third:
            return "first"
        if third > first:
            return "third"
        return "mixed"

    def has_dialogue(self, story: str) -> bool:
        return ('"' in story) or ("“" in story) or ("”" in story)

    def row_qc(self, cand: Candidate) -> None:
        reasons: list[str] = []
        flags: list[str] = []
        if not is_printable_narrative(cand.story):
            reasons.append("empty_or_nonprintable")
        n_words = word_count(cand.story)
        cand.n_words = n_words
        cand.n_chars = len(cand.story)
        if n_words < self.min_words:
            reasons.append("below_min_words")
        if n_words > self.max_words:
            reasons.append("above_max_words")
        normalized = normalize_for_qc(cand.story)
        leaks = self.leak_hits(cand.research_category, normalized)
        if leaks:
            reasons.append("emotion_or_synonym_leakage")
            flags.append("leak:" + ",".join(leaks))
        for phrase in self.generator_phrases:
            if phrase in normalized:
                reasons.append("generator_self_reference")
                break
        sentences = [
            s.strip()
            for s in re.split(r"[.!?]+", cand.story)
            if s.strip()
        ]
        if sentences:
            counts = Counter(sentences)
            if max(counts.values()) >= self.repeat_exclude_min:
                reasons.append("repeated_sentence_template")
        cand.perspective = self.perspective(cand.story)
        cand.has_dialogue = self.has_dialogue(cand.story)
        relax_hit = self.leak_patterns["relaxation"].search(normalized)
        calm_hit = self.leak_patterns["calmness"].search(normalized)
        if cand.research_category == "calmness" and relax_hit:
            flags.append("calmness_relaxation_lexical_overlap")
        if cand.research_category == "relaxation" and calm_hit:
            flags.append("relaxation_calmness_lexical_overlap")
        cand.reasons = reasons
        cand.flags = flags
        cand.include = not reasons

    def _minhash(self, grams: frozenset[str]) -> np.ndarray:
        sig = np.full(self.n_perm, np.iinfo(np.int64).max, dtype=np.int64)
        if not grams:
            return sig
        hashes = np.fromiter(
            (
                int.from_bytes(
                    hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(),
                    "little",
                )
                & 0x7FFFFFFF
                for g in grams
            ),
            dtype=np.int64,
            count=len(grams),
        )
        for i in range(self.n_perm):
            mixed = (self._a[i] * hashes + self._b[i]) % self._prime
            sig[i] = int(mixed.min())
        return sig

    def apply_global_duplicates(self, rows: list[Candidate]) -> dict[str, Any]:
        eligible = [r for r in rows if r.include]
        exact_groups: dict[str, list[Candidate]] = defaultdict(list)
        for row in eligible:
            exact_groups[row.normalized_hash].append(row)

        exact_extra = 0
        representatives: list[Candidate] = []
        for _h, group in exact_groups.items():
            topics = {r.topic for r in group}
            group_sorted = sorted(
                group,
                key=lambda r: (
                    r.normalized_hash,
                    r.topic,
                    r.research_category,
                    r.source_row_index,
                ),
            )
            if len(topics) > 1:
                for row in group_sorted:
                    row.include = False
                    row.reasons.append("exact_duplicate_multi_topic_cluster")
                    exact_extra += 1
                continue
            representatives.append(group_sorted[0])
            for extra in group_sorted[1:]:
                extra.include = False
                extra.reasons.append("exact_duplicate")
                exact_extra += 1

        grams = [
            char_ngrams(normalize_for_qc(r.story), self.ngram_n)
            for r in representatives
        ]
        signatures = [self._minhash(g) for g in grams]
        buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
        for idx, sig in enumerate(signatures):
            for band in range(self.n_bands):
                start = band * self.n_rows
                key = (band, sig[start : start + self.n_rows].tobytes())
                buckets[key].append(idx)

        parent = list(range(len(representatives)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        checked: set[tuple[int, int]] = set()
        near_pairs = 0
        for members in buckets.values():
            if len(members) < 2:
                continue
            uniq = sorted(set(members))
            for i_pos, i in enumerate(uniq):
                for j in uniq[i_pos + 1 :]:
                    pair = (i, j)
                    if pair in checked:
                        continue
                    checked.add(pair)
                    if jaccard(grams[i], grams[j]) >= self.threshold:
                        union(i, j)
                        near_pairs += 1

        clusters: dict[int, list[int]] = defaultdict(list)
        for i in range(len(representatives)):
            clusters[find(i)].append(i)

        multi_topic_excluded = 0
        within_topic_excluded = 0
        hash_to_rep = {r.normalized_hash: r for r in representatives}
        for members in clusters.values():
            if len(members) < 2:
                continue
            recs = [representatives[i] for i in members]
            topics = {r.topic for r in recs}
            if len(topics) > 1:
                hashes = {r.normalized_hash for r in recs}
                for row in eligible:
                    if row.normalized_hash in hashes and row.include:
                        row.include = False
                        row.reasons.append("near_duplicate_multi_topic_cluster")
                        multi_topic_excluded += 1
                    elif (
                        row.normalized_hash in hashes
                        and "exact_duplicate" in row.reasons
                    ):
                        row.reasons.append("near_duplicate_multi_topic_cluster")
                continue
            keep = min(recs, key=lambda r: r.normalized_hash)
            for rec in recs:
                if rec is keep:
                    continue
                rec.include = False
                rec.reasons.append("near_duplicate_within_topic")
                within_topic_excluded += 1
            # Exact extras of excluded near-dup members stay excluded.
            _ = hash_to_rep

        # Identical openings: flag only.
        openings = Counter(
            normalize_for_qc(r.story)[: self.opening_chars]
            for r in rows
            if r.include
        )
        for row in rows:
            if not row.include:
                continue
            opening = normalize_for_qc(row.story)[: self.opening_chars]
            if openings[opening] >= self.opening_flag_min:
                row.flags.append("identical_opening_template")

        return {
            "n_exact_duplicate_extras": exact_extra,
            "n_near_duplicate_pairs_verified": near_pairs,
            "n_multi_topic_cluster_exclusions": multi_topic_excluded,
            "n_within_topic_near_duplicate_exclusions": within_topic_excluded,
            "n_lsh_candidate_pairs_checked": len(checked),
        }


def make_candidate(
    *,
    source_file: str,
    source_row_index: int,
    emotion: str | None,
    topic: str,
    story: str,
    category: str,
) -> Candidate:
    label = emotion if emotion is not None else "neutral"
    row_hash = original_story_hash(f"{label}\t{topic}\t{story}")
    return Candidate(
        source_file=source_file,
        source_row_index=source_row_index,
        original_emotion_label=label,
        research_category=category,
        topic=topic,
        story=story,
        source_row_hash=row_hash,
        text_hash=original_story_hash(story),
        normalized_hash=normalized_text_hash(story),
        n_words=word_count(story),
        n_chars=len(story),
    )


def load_source_candidates() -> list[Candidate]:
    import pyarrow.parquet as pq

    from routerinterp.datasets.config import load_dataset_config
    from routerinterp.datasets.paths import raw_root

    cfg = load_dataset_config()
    files = cfg["source"]["files"]
    root = raw_root()
    stories = pq.read_table(root / files["stories"])
    neutrals = pq.read_table(root / files["neutral_stories"])
    wanted = {CATEGORY_SOURCE_LABELS[c]: c for c in AFFECTIVE_CATEGORIES}
    out: list[Candidate] = []
    emotions = stories.column("emotion").to_pylist()
    topics = stories.column("topic").to_pylist()
    texts = stories.column("story").to_pylist()
    triples = zip(emotions, topics, texts, strict=True)
    for i, (emotion, topic, story) in enumerate(triples):
        cat = wanted.get(str(emotion))
        if cat is None:
            continue
        out.append(
            make_candidate(
                source_file=files["stories"],
                source_row_index=i,
                emotion=str(emotion),
                topic=str(topic),
                story=str(story),
                category=cat,
            )
        )
    n_topics = neutrals.column("topic").to_pylist()
    n_texts = neutrals.column("story").to_pylist()
    for i, (topic, story) in enumerate(zip(n_topics, n_texts, strict=True)):
        out.append(
            make_candidate(
                source_file=files["neutral_stories"],
                source_row_index=i,
                emotion=None,
                topic=str(topic),
                story=str(story),
                category="neutral",
            )
        )
    return out
