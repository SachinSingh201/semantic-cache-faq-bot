"""Unit and integration tests for guards, FAISS cache store, and bot workflow."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from src.bot import SemanticCacheBot
from src.cache_store import FaissSemanticCache
from src.config import Settings
from src.guards import check_negation_guard, check_pii_guard, check_topic_guard, check_ttl_guard
from src.llm_client import LLMResponse


class FakeEmbedder:
    """Lightweight deterministic embedder for unit tests (avoids network model load)."""

    dimension = 4

    _VECTORS = {
        "refund": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "cancel": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "shipping": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        "other": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }

    def encode_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        if "refund" in lower:
            return self._VECTORS["refund"]
        if "cancel" in lower:
            return self._VECTORS["cancel"]
        if "ship" in lower or "delivery" in lower:
            return self._VECTORS["shipping"]
        return self._VECTORS["other"]

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.encode_one(t) for t in texts])


class StubLLM:
    """Counts calls so tests verify cache hits avoid LLM invocations."""

    def __init__(self, reply_text: str = "Refunds take 3-5 business days.") -> None:
        self.calls = 0
        self.reply_text = reply_text

    def generate(
        self,
        question: str,
        preference: str = "concise",
        order_context: str | None = None,
        policy_context: str | None = None,
    ) -> LLMResponse:
        self.calls += 1
        text = order_context or policy_context or self.reply_text
        return LLMResponse(
            text=text,
            tokens_used=50,
            latency_ms=12.0,
            provider="stub",
            model="stub-1",
        )


def test_negation_guard_catches_english_and_hinglish_flips() -> None:
    assert not check_negation_guard("refund nahi milega kya?", "refund kab milega?").allowed
    assert not check_negation_guard("Do not cancel my order", "Can I cancel my order?").allowed
    assert not check_negation_guard("COD mat lagao", "Is COD available?").allowed
    assert not check_negation_guard("What items can't be returned?", "How do I return an item?").allowed
    assert check_negation_guard("refund kab milega?", "When will I get my refund?").allowed
    assert check_negation_guard("promo code nahi lag raha", "Why is my promo code not applying?").allowed


def test_topic_guard_blocks_near_miss_negatives() -> None:
    assert not check_topic_guard("How do I cancel my membership?", "How do I cancel an order?").allowed
    assert not check_topic_guard("How long does delivery take?", "How long does a refund take?").allowed
    assert not check_topic_guard(
        "Can I return a product after the return window has closed?",
        "What is your return policy?",
    ).allowed
    assert not check_topic_guard("Do I have to pay for return shipping?", "What is your return policy?").allowed
    assert check_topic_guard("Steps to cancel a purchase?", "How do I cancel an order?").allowed


def test_pii_guard_blocks_order_ids_emails_and_phones() -> None:
    assert not check_pii_guard("Check my order ORD-98421").allowed
    assert not check_pii_guard("Email receipt to priya@example.com").allowed
    assert not check_pii_guard("OTP missing on 9876543210").allowed
    assert check_pii_guard("How long does standard delivery take?").allowed


def test_ttl_guard_expires_old_entries() -> None:
    now = 1_000_000.0
    assert check_ttl_guard(created_at=now - 60, ttl_seconds=3600, now=now).allowed
    assert not check_ttl_guard(created_at=now - 7200, ttl_seconds=3600, now=now).allowed


def test_faiss_save_and_load_without_pickle(tmp_path: Path) -> None:
    store = FaissSemanticCache(dimension=4, default_ttl_days=7)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    store.add(vec, question="refund kab milega?", answer="3-5 days", faq_id="faq_01")
    store.save(tmp_path)

    assert (tmp_path / "cache.faiss").exists()
    assert (tmp_path / "entries.json").exists()

    loaded = FaissSemanticCache.load(tmp_path)
    assert len(loaded) == 1
    results = loaded.search(vec, top_k=1)
    assert len(results) == 1
    assert results[0].entry is not None
    assert results[0].entry.faq_id == "faq_01"
    assert results[0].similarity == pytest.approx(1.0, abs=1e-5)


def test_bot_cache_hit_miss_negation_and_pii(tmp_path: Path) -> None:
    cfg = Settings(similarity_threshold=0.80, log_path=tmp_path / "requests.jsonl")
    embedder = FakeEmbedder()
    cache = FaissSemanticCache(dimension=embedder.dimension, default_ttl_days=7)
    llm = StubLLM()
    bot = SemanticCacheBot(settings=cfg, embedder=embedder, cache=cache, llm=llm)

    # 1. Cold miss calls LLM and populates cache
    r1 = bot.ask("When will I get my refund?")
    assert r1.status == "miss"
    assert r1.cached_after_miss is True
    assert llm.calls == 1

    # 2. Paraphrase hits cache with 0 LLM calls
    r2 = bot.ask("refund kab milega?")
    assert r2.status == "hit"
    assert r2.tokens_used == 0
    assert llm.calls == 1

    # 3. Negation mismatch bypasses cache even with identical vector
    r3 = bot.ask("refund nahi milega kya?")
    assert r3.status == "miss"
    assert r3.guard_triggered is not None and "negation_mismatch" in r3.guard_triggered
    assert llm.calls == 2

    # 4. PII query neither reads nor writes shared cache
    r4 = bot.ask("Where is refund for order ORD-55210?")
    assert r4.status == "miss"
    assert r4.cached_after_miss is False
    assert r4.guard_triggered is not None and "pii_detected" in r4.guard_triggered
    assert "ORD-55210" in r4.answer
    assert llm.calls == 3

    # 5. Unknown random order ID clearly states no order exists & frames per preference
    r5 = bot.ask("Check status for order ORD-99999", preference="hinglish")
    assert r5.status == "miss"
    assert r5.cached_after_miss is False
    assert "don't have an order with ID ORD-99999" in r5.answer
    assert llm.calls == 4


def test_dataset_integrity() -> None:
    root = Path(__file__).resolve().parent.parent
    faqs = json.loads((root / "data" / "faqs.json").read_text(encoding="utf-8"))
    tests = json.loads((root / "data" / "test_questions.json").read_text(encoding="utf-8"))
    assert len(faqs) == 30
    assert len(tests) == 100
    faq_ids = {f["faq_id"] for f in faqs}
    positives = [t for t in tests if t["expected_faq_id"] != "none"]
    negatives = [t for t in tests if t["expected_faq_id"] == "none"]
    assert len(positives) == 60
    assert len(negatives) == 40
    assert all(t["expected_faq_id"] in faq_ids for t in positives)
