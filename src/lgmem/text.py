"""Tokenization, anchor normalization and matching."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List

STOPWORDS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}


QUERY_CONCEPT_STOPWORDS = STOPWORDS | {
    "actually",
    "answer",
    "been",
    "between",
    "could",
    "currently",
    "different",
    "going",
    "had",
    "help",
    "long",
    "many",
    "much",
    "need",
    "previous",
    "recently",
    "remind",
    "since",
    "spent",
    "time",
    "total",
    "types",
    "used",
    "visit",
    "was",
    "were",
    "wondering",
}


def bool_config(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


def dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    output = []
    for item in items:
        normalized = canonical_entity(item)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        output.append(normalized)
    return output


def token_set(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,}|[0-9]+(?:\.[0-9]+)?%?", text or "")
        if tok.lower() not in STOPWORDS
    }


def token_counter(text: str) -> Counter:
    return Counter(
        tok.lower()
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,}|[0-9]+(?:\.[0-9]+)?%?", text or "")
        if tok.lower() not in STOPWORDS
    )


def cosine_counter(first: Counter, second: Counter) -> float:
    if not first or not second:
        return 0.0
    common = set(first) & set(second)
    numerator = sum(first[tok] * second[tok] for tok in common)
    first_norm = math.sqrt(sum(value * value for value in first.values()))
    second_norm = math.sqrt(sum(value * value for value in second.values()))
    if first_norm <= 0 or second_norm <= 0:
        return 0.0
    return numerator / (first_norm * second_norm)


def min_max_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1e-12:
        return {key: 1.0 for key in scores}
    return {key: (value - lo) / (hi - lo) for key, value in scores.items()}


def chunk_text_by_chars(text: str, max_chars: int) -> List[str]:
    text = str(text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        chunk = text[start : start + max_chars].strip()
        if chunk:
            chunks.append(chunk)
        start += max_chars
    return chunks


def split_sentences(text: str, max_sentence_chars: int = 700) -> List[str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text)
    sentences: List[str] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        sentences.extend(chunk_text_by_chars(piece, max_sentence_chars))
    return sentences or [text[:max_sentence_chars]]


def canonical_entity(entity: str) -> str:
    normalized = re.sub(r"\s+", " ", entity or "").strip().lower()
    normalized = normalized.strip(".,:;!?()[]{}'\"")
    return normalized


ANCHOR_TYPE_PREFIXES = ("ner::", "textrank::")


def anchor_type(anchor: str) -> str:
    text = str(anchor or "")
    for prefix in ANCHOR_TYPE_PREFIXES:
        if text.startswith(prefix):
            return prefix[:-2]
    return ""


def anchor_display_text(anchor: str) -> str:
    text = str(anchor or "")
    for prefix in ANCHOR_TYPE_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def make_typed_anchor(kind: str, text: str) -> str:
    normalized = canonical_entity(text)
    return f"{kind}::{normalized}" if normalized else ""


def normalized_seed_key(text: str) -> str:
    normalized = canonical_entity(anchor_display_text(text))
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def acronym_from_text(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", text or "")
    if len(tokens) < 2:
        return ""
    letters = "".join(token[0] for token in tokens if token)
    if 3 <= len(letters) <= 12:
        return letters.lower()
    return ""


def seed_exact_keys(text: str) -> List[str]:
    keys = []
    full = normalized_seed_key(text)
    if full:
        keys.append(full)
    display_text = anchor_display_text(text)
    without_parentheses = re.sub(r"\([^)]*\)", " ", display_text or "")
    stripped = normalized_seed_key(without_parentheses)
    if stripped and stripped != full:
        keys.append(stripped)
    return dedupe_preserve_order(keys)


def entity_acronym_keys(text: str) -> List[str]:
    keys = []
    display_text = anchor_display_text(text)
    raw = canonical_entity(display_text)
    if re.fullmatch(r"[a-z0-9]{3,12}", raw or ""):
        keys.append(raw)
    for match in re.findall(r"\(([^)]{2,20})\)", display_text or ""):
        key = normalized_seed_key(match).replace(" ", "")
        if 3 <= len(key) <= 12:
            keys.append(key)
    acronym = acronym_from_text(display_text)
    if acronym:
        keys.append(acronym)
    return dedupe_preserve_order(keys)


def candidate_acronym_keys(text: str) -> List[str]:
    keys = []
    display_text = anchor_display_text(text)
    raw = canonical_entity(display_text)
    if re.fullmatch(r"[a-z0-9]{3,12}", raw or ""):
        keys.append(raw)
    for match in re.findall(r"\(([^)]{3,20})\)", display_text or ""):
        key = normalized_seed_key(match).replace(" ", "")
        if 3 <= len(key) <= 12:
            keys.append(key)
    return dedupe_preserve_order(keys)


def regex_entities(text: str, max_entities: int = 24) -> List[str]:
    """Dependency-free entity/keyphrase extractor.

    This is a bootstrap fallback, not the final NER design. It keeps capitalized
    spans, acronym-like tokens, numbers/percentages, and salient long tokens.
    """

    candidates: List[str] = []
    capitalized = re.findall(
        r"\b(?:[A-Z][A-Za-z0-9_\-]*(?:\s+[A-Z][A-Za-z0-9_\-]*){0,4})\b",
        text or "",
    )
    candidates.extend(capitalized)
    candidates.extend(re.findall(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b", text or ""))
    candidates.extend(re.findall(r"\b\d+(?:\.\d+)?%?\b", text or ""))

    words = [tok for tok in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{3,}", text or "") if tok.lower() not in STOPWORDS]
    counts = Counter(tok.lower() for tok in words)
    candidates.extend(tok for tok, _ in counts.most_common(max_entities))

    seen = set()
    entities: List[str] = []
    for candidate in candidates:
        ent = canonical_entity(candidate)
        if len(ent) < 2 or ent in STOPWORDS or ent in seen:
            continue
        seen.add(ent)
        entities.append(ent)
        if len(entities) >= max_entities:
            break
    return entities
