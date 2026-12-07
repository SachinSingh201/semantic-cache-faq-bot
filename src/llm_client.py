"""Unified LLM client supporting Ollama, OpenAI, Anthropic, Gemini, and offline fallback."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import httpx

from src.config import Settings

_ORDER_ID_RE = re.compile(r"\b(ORD[-_#]?(?:ZM[-_]?)?\d{4,})\b", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are a concise, helpful e-commerce customer support assistant for ZonMart. "
    "Tailor your tone to the customer's requested preference (concise, detailed, or hinglish). "
    "If an order ID lookup result is provided, answer specifically using that order status; "
    "if the order ID is not found, clearly say we don't have an order with that ID. "
    "Never invent order-specific details you do not have."
)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from any configured LLM backend."""

    text: str
    tokens_used: int
    latency_ms: float
    provider: str
    model: str


class LLMClient:
    """Calls the configured LLM provider with timeout and clean error reporting."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate(
        self,
        question: str,
        preference: str = "concise",
        order_context: str | None = None,
        policy_context: str | None = None,
    ) -> LLMResponse:
        """Generate an answer for a cache-miss user question."""
        provider = self.settings.llm_provider
        if provider == "ollama":
            return self._call_ollama(question, preference=preference, order_context=order_context, policy_context=policy_context)
        if provider == "openai":
            return self._call_openai(question)
        if provider == "anthropic":
            return self._call_anthropic(question)
        if provider == "gemini":
            return self._call_gemini(question, preference=preference, order_context=order_context, policy_context=policy_context)
        if provider == "local-faq-fallback":
            return self._local_fallback(question, preference=preference, order_context=order_context, policy_context=policy_context)
        raise ValueError(f"Unsupported LLM provider: {provider}")

    def is_ollama_available(self) -> bool:
        """Check whether the configured Ollama server is reachable."""
        try:
            with httpx.Client(trust_env=False, timeout=2.0) as client:
                resp = client.get(f"{self.settings.ollama_base_url}/api/tags")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def _call_ollama(
        self,
        question: str,
        preference: str = "concise",
        order_context: str | None = None,
        policy_context: str | None = None,
    ) -> LLMResponse:
        url = f"{self.settings.ollama_base_url}/api/chat"
        user_msg = f"Preference: {preference}\n"
        if order_context:
            user_msg += f"Order Lookup Result: {order_context}\n"
        if policy_context:
            user_msg += f"Store Policy Reference: {policy_context}\n"
        user_msg += f"Customer Question: {question}"
        payload = {
            "model": self.settings.ollama_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2, "num_predict": 160, "num_ctx": 2048, "num_gpu": 0},
        }
        start = time.perf_counter()
        with httpx.Client(trust_env=False, timeout=120.0) as client:
            resp = client.post(url, json=payload)
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        data = resp.json()
        text = data.get("message", {}).get("content", "").strip()
        prompt_tokens = int(data.get("prompt_eval_count", 0))
        eval_tokens = int(data.get("eval_count", 0))
        return LLMResponse(
            text=text,
            tokens_used=prompt_tokens + eval_tokens,
            latency_ms=elapsed_ms,
            provider="ollama",
            model=self.settings.ollama_model,
        )

    def _call_openai(self, question: str) -> LLMResponse:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in .env")
        start = time.perf_counter()
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
            json={
                "model": self.settings.openai_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                "temperature": 0.2,
                "max_tokens": 180,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        tokens = int(data.get("usage", {}).get("total_tokens", 0))
        return LLMResponse(
            text=text,
            tokens_used=tokens,
            latency_ms=elapsed_ms,
            provider="openai",
            model=self.settings.openai_model,
        )

    def _call_anthropic(self, question: str) -> LLMResponse:
        if not self.settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set in .env")
        start = time.perf_counter()
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.settings.anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": self.settings.anthropic_model,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": question}],
                "max_tokens": 180,
                "temperature": 0.2,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        data = resp.json()
        text = data["content"][0]["text"].strip()
        usage = data.get("usage", {})
        tokens = int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
        return LLMResponse(
            text=text,
            tokens_used=tokens,
            latency_ms=elapsed_ms,
            provider="anthropic",
            model=self.settings.anthropic_model,
        )

    def _call_gemini(
        self,
        question: str,
        preference: str = "concise",
        order_context: str | None = None,
        policy_context: str | None = None,
    ) -> LLMResponse:
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        user_msg = f"Preference: {preference}\n"
        if order_context:
            user_msg += f"Order Lookup Result: {order_context}\n"
        if policy_context:
            user_msg += f"Store Policy Reference: {policy_context}\n"
        user_msg += f"Customer Question: {question}"
        start = time.perf_counter()
        resp = httpx.post(
            url,
            headers={"x-goog-api-key": self.settings.gemini_api_key},
            json={
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": user_msg}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 200},
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        tokens = int(data.get("usageMetadata", {}).get("totalTokenCount", 0))
        return LLMResponse(
            text=text,
            tokens_used=tokens,
            latency_ms=elapsed_ms,
            provider="gemini",
            model=self.settings.gemini_model,
        )

    def _local_fallback(
        self,
        question: str,
        preference: str = "concise",
        order_context: str | None = None,
        policy_context: str | None = None,
    ) -> LLMResponse:
        """Customer-aware KB-grounded fallback used when no live LLM server is running."""
        start = time.perf_counter()
        lower = question.lower()
        orders = {}
        if self.settings.demo_orders_path.exists():
            orders = json.loads(self.settings.demo_orders_path.read_text(encoding="utf-8"))

        order_match = _ORDER_ID_RE.search(question)
        if order_match:
            oid = order_match.group(1).upper().lstrip("#")
            if oid in orders:
                info = orders[oid]
                base = f"Order {oid} ({info['item']}, Rs {info['amount_inr']}) is currently '{info['status']}'. {info['refund_status']}"
            else:
                base = f"We don't have an order with ID {oid} in our records. Please double-check the order number in My Orders or contact support."
        elif order_context:
            base = order_context
        elif policy_context:
            base = policy_context
        elif any(w in lower for w in ("nahi", "not ", "no ", "mat ", "never")):
            base = (
                "Understood—no unwanted changes or cancellations will be applied automatically. "
                "If you want to keep your order or stop a return pickup, open My Orders and click Cancel Return Request, or contact live chat (8 AM – 11 PM IST)."
            )
        else:
            base = (
                "This question appears outside our standard automated FAQ policies. "
                "Please open Help -> Contact Us in My Orders or reach live chat support (8 AM – 11 PM IST) for specialized assistance."
            )

        reply = frame_for_preference(base, preference)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=reply,
            tokens_used=45,
            latency_ms=elapsed_ms,
            provider="local-faq-fallback",
            model="deterministic-offline",
        )


def frame_for_preference(answer: str, preference: str) -> str:
    """Adapt an answer's framing to the customer's chosen preference."""
    pref = (preference or "concise").lower()
    if pref == "detailed":
        return f"{answer}\n\nNext steps: Open My Orders in your ZonMart account if you need live tracking or wish to contact support (8 AM – 11 PM IST)."
    if pref == "hinglish":
        return f"Namaste! {answer} (Agar aapko aur madad chahiye toh My Orders check karein ya 8 AM – 11 PM live chat par contact karein.)"
    return answer
