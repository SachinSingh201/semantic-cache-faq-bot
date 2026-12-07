"""End-to-end Semantic Cache FAQ Bot pipeline and JSONL request logger."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from src.cache_store import FaissSemanticCache
from src.config import Settings
from src.embedder import Embedder
from src.guards import check_negation_guard, check_pii_guard, check_topic_guard, check_ttl_guard
from src.llm_client import LLMClient, LLMResponse, frame_for_preference

_ORDER_ID_RE = re.compile(r"\b(ORD[-_#]?(?:ZM[-_]?)?\d{4,})\b", re.IGNORECASE)


class LLMProtocol(Protocol):
    """Minimal protocol for dependency-injecting an LLM client in tests."""

    def generate(
        self,
        question: str,
        preference: str = "concise",
        order_context: str | None = None,
        policy_context: str | None = None,
    ) -> LLMResponse: ...


class LLMProtocol(Protocol):
    """Minimal protocol for dependency-injecting an LLM client in tests."""

    def generate(self, question: str) -> LLMResponse: ...


@dataclass(frozen=True)
class BotReply:
    """Structured response and telemetry for one user query."""

    timestamp: str
    question: str
    answer: str
    status: str  # "hit" | "miss"
    similarity: float
    matched_faq_id: str | None
    matched_question: str | None
    guard_triggered: str | None
    cached_after_miss: bool
    latency_ms: float
    tokens_used: int
    provider: str


class SemanticCacheBot:
    """FAQ bot combining FAISS semantic lookup, safety guards, and LLM fallback."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        cache: FaissSemanticCache,
        llm: LLMProtocol,
        log_path: Path | None = None,
        enable_negation_guard: bool = True,
        enable_pii_guard: bool = True,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.cache = cache
        self.llm = llm
        self.log_path = log_path or settings.log_path
        self.enable_negation_guard = enable_negation_guard
        self.enable_pii_guard = enable_pii_guard

    def seed_faqs(self, faqs_path: Path | None = None) -> int:
        """Load canonical FAQs from JSON into the semantic cache."""
        path = faqs_path or self.settings.faqs_path
        faqs = json.loads(path.read_text(encoding="utf-8"))
        vectors = self.embedder.encode([item["question"] for item in faqs])
        self.cache.seed_batch(vectors, faqs)
        return len(faqs)

    def seed_kb_policies(self, kb_path: Path | None = None) -> int:
        """Seed expanded ZonMart KB canonical questions & paraphrases into the live cache."""
        path = kb_path or self.settings.kb_policies_path
        if not path.exists():
            return self.seed_faqs()
        topics = json.loads(path.read_text(encoding="utf-8"))
        items: list[dict[str, str]] = []
        for topic in topics:
            for q in topic.get("canonical_questions", []):
                items.append({"faq_id": topic["topic_id"], "question": q, "answer": topic["answer"]})
        vectors = self.embedder.encode([item["question"] for item in items])
        self.cache.seed_batch(vectors, items)
        return len(items)

    def ask(
        self,
        question: str,
        threshold: float | None = None,
        write_on_miss: bool = True,
        preference: str = "concise",
    ) -> BotReply:
        """Answer a question using semantic cache first, falling back to LLM on miss."""
        t0 = time.perf_counter()
        active_threshold = self.settings.similarity_threshold if threshold is None else threshold
        guard_triggered: str | None = None
        order_context = self._lookup_order_context(question)

        # 1. PII guard on incoming query: never serve or store shared cache for user-specific queries.
        if self.enable_pii_guard:
            pii_check = check_pii_guard(question)
            if not pii_check.allowed:
                guard_triggered = pii_check.reason
                return self._handle_miss(
                    question=question,
                    t0=t0,
                    similarity=0.0,
                    matched_faq_id=None,
                    matched_question=None,
                    guard_triggered=guard_triggered,
                    write_on_miss=False,
                    query_vector=None,
                    preference=preference,
                    order_context=order_context,
                )

        # 2. Embed normalized query and retrieve nearest cached entry.
        query_vec = self.embedder.encode_one(question)
        hits = self.cache.search(query_vec, top_k=1)

        if hits:
            top = hits[0]
            assert top.entry is not None
            similarity = top.similarity
            matched_faq_id = top.entry.faq_id
            matched_question = top.entry.question

            if similarity >= active_threshold:
                ttl_check = check_ttl_guard(top.entry.created_at, top.entry.ttl_seconds)
                if not ttl_check.allowed:
                    guard_triggered = ttl_check.reason
                elif self.enable_negation_guard:
                    neg_check = check_negation_guard(question, top.entry.question)
                    if not neg_check.allowed:
                        guard_triggered = neg_check.reason
                if guard_triggered is None:
                    topic_check = check_topic_guard(question, top.entry.question)
                    if not topic_check.allowed:
                        guard_triggered = topic_check.reason

                if guard_triggered is None:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    framed_answer = frame_for_preference(top.entry.answer, preference)
                    reply = BotReply(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        question=question,
                        answer=framed_answer,
                        status="hit",
                        similarity=round(similarity, 4),
                        matched_faq_id=matched_faq_id,
                        matched_question=matched_question,
                        guard_triggered=None,
                        cached_after_miss=False,
                        latency_ms=round(latency_ms, 2),
                        tokens_used=0,
                        provider="semantic-cache",
                    )
                    self._log(reply)
                    return reply
        else:
            similarity = 0.0
            matched_faq_id = None
            matched_question = None

        policy_context = self._lookup_policy_context(question)
        return self._handle_miss(
            question=question,
            t0=t0,
            similarity=similarity,
            matched_faq_id=matched_faq_id,
            matched_question=matched_question,
            guard_triggered=guard_triggered,
            write_on_miss=write_on_miss,
            query_vector=query_vec,
            preference=preference,
            order_context=order_context,
            policy_context=policy_context,
        )

    def _lookup_policy_context(self, question: str) -> str | None:
        """Find best matching store policy answer on a cache miss from kb_policies.json and faqs.json."""
        lower = question.lower()
        q_words = set(re.findall(r"[a-z0-9']+", lower))
        best_score = 0.0
        best_answer: str | None = None

        if self.settings.kb_policies_path.exists():
            topics = json.loads(self.settings.kb_policies_path.read_text(encoding="utf-8"))
            for topic in topics:
                score = 0.0
                for kw in topic.get("keywords", []):
                    if kw.lower() in lower:
                        score += 3.0 + len(kw.split())
                for cq in topic.get("canonical_questions", []):
                    c_words = set(re.findall(r"[a-z0-9']+", cq.lower()))
                    if c_words:
                        overlap = len(q_words & c_words) / len(q_words | c_words)
                        score = max(score, overlap * 5.0)
                if score > best_score:
                    best_score = score
                    best_answer = str(topic["answer"])

        if self.settings.faqs_path.exists():
            faqs = json.loads(self.settings.faqs_path.read_text(encoding="utf-8"))
            for faq in faqs:
                c_words = set(re.findall(r"[a-z0-9']+", str(faq["question"]).lower()))
                if c_words:
                    overlap = len(q_words & c_words) / len(q_words | c_words)
                    score = overlap * 5.0
                    if score > best_score:
                        best_score = score
                        best_answer = str(faq["answer"])

        return best_answer if best_score >= 1.5 else None

    def _lookup_order_context(self, question: str) -> str | None:
        match = _ORDER_ID_RE.search(question)
        if not match:
            return None
        oid = match.group(1).upper().lstrip("#")
        if self.settings.demo_orders_path.exists():
            orders = json.loads(self.settings.demo_orders_path.read_text(encoding="utf-8"))
            if oid in orders:
                info = orders[oid]
                return f"Order {oid} ({info['item']}, Rs {info['amount_inr']}) is currently '{info['status']}'. {info['refund_status']}"
        return f"We don't have an order with ID {oid} in our records. Please double-check the order number in My Orders or contact support."

    def _handle_miss(
        self,
        *,
        question: str,
        t0: float,
        similarity: float,
        matched_faq_id: str | None,
        matched_question: str | None,
        guard_triggered: str | None,
        write_on_miss: bool,
        query_vector,
        preference: str = "concise",
        order_context: str | None = None,
        policy_context: str | None = None,
    ) -> BotReply:
        llm_resp = self.llm.generate(
            question,
            preference=preference,
            order_context=order_context,
            policy_context=policy_context,
        )
        cached_after_miss = False

        if write_on_miss and query_vector is not None:
            answer_safe = True
            if self.enable_pii_guard:
                ans_pii = check_pii_guard(llm_resp.text)
                if not ans_pii.allowed:
                    answer_safe = False
                    guard_triggered = guard_triggered or f"answer_{ans_pii.reason}"
            if answer_safe:
                self.cache.add(vector=query_vector, question=question, answer=llm_resp.text, faq_id="llm_cached")
                cached_after_miss = True

        latency_ms = (time.perf_counter() - t0) * 1000.0
        reply = BotReply(
            timestamp=datetime.now(timezone.utc).isoformat(),
            question=question,
            answer=llm_resp.text,
            status="miss",
            similarity=round(similarity, 4),
            matched_faq_id=matched_faq_id,
            matched_question=matched_question,
            guard_triggered=guard_triggered,
            cached_after_miss=cached_after_miss,
            latency_ms=round(latency_ms, 2),
            tokens_used=llm_resp.tokens_used,
            provider=f"{llm_resp.provider}:{llm_resp.model}",
        )
        self._log(reply)
        return reply

    def _log(self, reply: BotReply) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(reply), ensure_ascii=False) + "\n")


def build_default_bot(settings: Settings | None = None, seed: bool = True) -> SemanticCacheBot:
    """Construct a ready-to-run bot instance from settings."""
    cfg = settings or Settings()
    embedder = Embedder(cfg.embedding_model)
    cache = FaissSemanticCache(dimension=embedder.dimension, default_ttl_days=cfg.cache_ttl_days)
    llm = LLMClient(cfg)
    bot = SemanticCacheBot(settings=cfg, embedder=embedder, cache=cache, llm=llm)
    if seed:
        bot.seed_faqs()
    return bot
