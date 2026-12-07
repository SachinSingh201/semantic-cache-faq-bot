"""Live 3-way repeat-question demo + negation guard + PII guard showcase."""

from __future__ import annotations

import argparse

from rich.console import Console
from rich.table import Table

from src.bot import SemanticCacheBot
from src.cache_store import FaissSemanticCache
from src.config import Settings
from src.embedder import Embedder
from src.llm_client import LLMClient


def run_demo(allow_fallback: bool = False) -> None:
    """Ask the same question 3 ways (miss -> hit -> hit) and test safety guards."""
    cfg = Settings()
    console = Console()
    embedder = Embedder(cfg.embedding_model)
    cache = FaissSemanticCache(dimension=embedder.dimension, default_ttl_days=cfg.cache_ttl_days)
    llm = LLMClient(cfg)

    if cfg.llm_provider == "ollama" and not llm.is_ollama_available():
        if not allow_fallback:
            raise RuntimeError(
                f"Ollama is not reachable at {cfg.ollama_base_url}. "
                "Start `ollama serve` or pass --fallback."
            )
        cfg = cfg.model_copy(update={"llm_provider": "local-faq-fallback"})
        llm = LLMClient(cfg)

    bot = SemanticCacheBot(
        settings=cfg,
        embedder=embedder,
        cache=cache,
        llm=llm,
        log_path=cfg.log_path,
    )

    demo_queries = [
        ("1. Cold start (Miss -> LLM)", "How long does it take to receive a refund after return pickup?"),
        ("2. Paraphrase #1 (Hit -> Cache)", "After return pickup, how many days to receive a refund?"),
        ("3. Paraphrase #2 (Hit -> Cache)", "How long to get a refund once the return is picked up?"),
        ("4. Hinglish cold miss -> caches Hinglish", "refund kab milega after return pickup?"),
        ("5. Hinglish repeat (Hit -> Cache)", "return pickup ke baad refund kab milega?"),
        ("6. Negation trap (Guard blocks -> LLM)", "refund nahi milega after return pickup?"),
        ("7. PII query (Guard bypasses -> LLM)", "Check refund for my order ORD-98421"),
    ]

    table = Table(title="Semantic Cache Live Demo (Miss -> Repeat Hits -> Bilingual & Safety Guards)")
    table.add_column("Scenario", style="cyan")
    table.add_column("Query")
    table.add_column("Status", style="bold")
    table.add_column("Similarity", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Guard")

    for label, query in demo_queries:
        reply = bot.ask(query, threshold=0.85)
        status_style = "[green]HIT[/green]" if reply.status == "hit" else "[yellow]MISS[/yellow]"
        table.add_row(
            label,
            query,
            status_style,
            f"{reply.similarity:.4f}",
            f"{reply.latency_ms:.2f}",
            str(reply.tokens_used),
            reply.guard_triggered or "-",
        )

    console.print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 3-way semantic cache demo.")
    parser.add_argument("--fallback", action="store_true", help="Allow offline deterministic fallback if Ollama is off.")
    args = parser.parse_args()
    run_demo(allow_fallback=args.fallback)
