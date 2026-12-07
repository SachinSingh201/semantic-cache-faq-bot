"""Cache safety guards: negation mismatch, PII/user-specific data, and TTL hygiene."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

# English + Hinglish negation cues used for asymmetric negation detection.
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "neither",
        "nor",
        "none",
        "nothing",
        "without",
        "dont",
        "don't",
        "doesnt",
        "doesn't",
        "didnt",
        "didn't",
        "wont",
        "won't",
        "cant",
        "can't",
        "cannot",
        "non-returnable",
        "nonreturnable",
        "couldnt",
        "couldn't",
        "shouldnt",
        "shouldn't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "nahi",
        "nahin",
        "na",
        "mat",
        "bina",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)

# Patterns identifying user-specific data that must never be cached globally.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("order_id", re.compile(r"\bORD[-_#]?\d{4,}\b", re.IGNORECASE)),
    ("email", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)),
    ("phone", re.compile(r"(?:\+?91[-\s]?)?\b[6-9]\d{9}\b")),
    ("account_or_card", re.compile(r"\b\d{10,16}\b")),
    ("named_user", re.compile(r"\bmy name is\s+[A-Z][a-z]+", re.IGNORECASE)),
    ("utr_id", re.compile(r"\bUTR[-_#:]?\s*[A-Z0-9]{8,}\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class GuardResult:
    """Outcome of running a cache guard check."""

    allowed: bool
    reason: str = ""


def extract_negation_tokens(text: str) -> set[str]:
    """Return all negation words found in the text."""
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(text)}
    return tokens & NEGATION_WORDS


def check_negation_guard(query: str, cached_question: str) -> GuardResult:
    """Skip cache if one text contains a negation cue and the other does not."""
    query_negs = extract_negation_tokens(query)
    cached_negs = extract_negation_tokens(cached_question)
    if bool(query_negs) != bool(cached_negs):
        return GuardResult(
            allowed=False,
            reason=f"negation_mismatch(query={sorted(query_negs)}, cached={sorted(cached_negs)})",
        )
    return GuardResult(allowed=True)


def detect_pii_types(text: str) -> list[str]:
    """Return list of matched PII/user-specific pattern names in text."""
    return [name for name, pattern in _PII_PATTERNS if pattern.search(text)]


def check_pii_guard(text: str) -> GuardResult:
    """Block shared caching when user-specific identifiers or PII appear."""
    hits = detect_pii_types(text)
    if hits:
        return GuardResult(allowed=False, reason=f"pii_detected({','.join(hits)})")
    return GuardResult(allowed=True)


def check_ttl_guard(created_at: float, ttl_seconds: float, now: float | None = None) -> GuardResult:
    """Reject cached entries whose TTL has expired."""
    current = time.time() if now is None else now
    if current - created_at > ttl_seconds:
        return GuardResult(allowed=False, reason="ttl_expired")
    return GuardResult(allowed=True)


# Mutually exclusive entity/sub-intent pairs that must not cross-hit in cache.
_CONFLICT_PAIRS: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = (
    ("order_vs_membership", frozenset({"order", "purchase"}), frozenset({"membership", "prime", "subscription"})),
    ("delivery_vs_refund", frozenset({"delivery", "shipping", "package", "parcel"}), frozenset({"refund", "money"})),
)

# Asymmetric qualifiers: if one text asks about these sub-intents and the other does not, skip cache hit.
_ASYMMETRIC_QUALIFIERS: tuple[tuple[str, frozenset[str]], ...] = (
    ("window_closed_vs_general", frozenset({"closed", "expired", "late"})),
    ("gift_vs_general", frozenset({"gift", "sender"})),
    ("fee_vs_general", frozenset({"pay", "fee", "fees", "charge", "charges", "cost"})),
)


def check_topic_guard(query: str, cached_question: str) -> GuardResult:
    """Prevent near-miss false hits between distinct topics sharing similar phrasing."""
    q_tokens = {tok.lower() for tok in _TOKEN_RE.findall(query)}
    c_tokens = {tok.lower() for tok in _TOKEN_RE.findall(cached_question)}

    for label, group_a, group_b in _CONFLICT_PAIRS:
        q_has_a, q_has_b = bool(q_tokens & group_a), bool(q_tokens & group_b)
        c_has_a, c_has_b = bool(c_tokens & group_a), bool(c_tokens & group_b)
        if (q_has_a and not q_has_b and c_has_b and not c_has_a) or (
            q_has_b and not q_has_a and c_has_a and not c_has_b
        ):
            return GuardResult(allowed=False, reason=f"topic_mismatch({label})")

    for label, qualifier_words in _ASYMMETRIC_QUALIFIERS:
        if bool(q_tokens & qualifier_words) != bool(c_tokens & qualifier_words):
            return GuardResult(allowed=False, reason=f"topic_mismatch({label})")

    return GuardResult(allowed=True)
