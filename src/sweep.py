"""Threshold sweep (0.75 -> 0.95) and uncached vs. cached latency benchmark."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from src.cache_store import FaissSemanticCache
from src.config import Settings
from src.embedder import Embedder
from src.guards import check_negation_guard, check_pii_guard
from src.llm_client import LLMClient

THRESHOLDS = [0.75, 0.80, 0.85, 0.90, 0.95]


@dataclass
class SweepRow:
    """Metrics for one threshold setting across all 100 labelled questions."""

    threshold: float
    negation_guard: bool
    total_questions: int
    hits: int
    true_hits: int
    false_hits: int
    misses: int
    hit_rate_pct: float
    in_scope_recall_pct: float
    llm_call_reduction_pct: float
    avg_latency_ms: float
    avg_cache_hit_latency_ms: float


def measure_real_llm_latency(llm: LLMClient, sample_questions: list[str]) -> tuple[float, str]:
    """Measure real LLM latency per call on sample questions using the configured provider."""
    latencies: list[float] = []
    provider_label = f"{llm.settings.llm_provider}:{llm.settings.ollama_model}"
    for q in sample_questions:
        resp = llm.generate(q)
        latencies.append(resp.latency_ms)
        provider_label = f"{resp.provider}:{resp.model}"
    return float(np.mean(latencies)), provider_label


def evaluate_threshold(
    *,
    faqs: list[dict[str, str]],
    faq_vectors: np.ndarray,
    test_items: list[dict[str, str]],
    test_vectors: np.ndarray,
    dimension: int,
    threshold: float,
    avg_llm_ms: float,
    enable_negation_guard: bool,
) -> tuple[SweepRow, list[dict[str, object]]]:
    """Evaluate one threshold cleanly against the 30-FAQ cache."""
    cache = FaissSemanticCache(dimension=dimension, default_ttl_days=7)
    cache.seed_batch(faq_vectors, faqs)

    hits = 0
    true_hits = 0
    false_hits = 0
    misses = 0
    total_latency_ms = 0.0
    hit_latencies_ms: list[float] = []
    caught_by_negation: list[dict[str, object]] = []

    for item, q_vec in zip(test_items, test_vectors):
        t0 = time.perf_counter()
        query = item["question"]
        expected = item["expected_faq_id"]

        pii = check_pii_guard(query)
        if not pii.allowed:
            lookup_ms = (time.perf_counter() - t0) * 1000.0
            misses += 1
            total_latency_ms += lookup_ms + avg_llm_ms
            continue

        top = cache.search(q_vec, top_k=1)[0]
        assert top.entry is not None
        similarity = top.similarity
        guard_blocked = False

        if similarity >= threshold and enable_negation_guard:
            neg = check_negation_guard(query, top.entry.question)
            if not neg.allowed:
                guard_blocked = True
                caught_by_negation.append(
                    {
                        "id": item["id"],
                        "query": query,
                        "matched_faq_id": top.entry.faq_id,
                        "matched_faq_question": top.entry.question,
                        "similarity": round(similarity, 4),
                        "expected_faq_id": expected,
                        "reason": neg.reason,
                    }
                )

        lookup_ms = (time.perf_counter() - t0) * 1000.0
        if similarity >= threshold and not guard_blocked:
            hits += 1
            hit_latencies_ms.append(lookup_ms)
            total_latency_ms += lookup_ms
            if top.entry.faq_id == expected:
                true_hits += 1
            else:
                false_hits += 1
        else:
            misses += 1
            total_latency_ms += lookup_ms + avg_llm_ms

    n = len(test_items)
    in_scope_total = sum(1 for item in test_items if item["expected_faq_id"] != "none")
    row = SweepRow(
        threshold=threshold,
        negation_guard=enable_negation_guard,
        total_questions=n,
        hits=hits,
        true_hits=true_hits,
        false_hits=false_hits,
        misses=misses,
        hit_rate_pct=round((hits / n) * 100.0, 1),
        in_scope_recall_pct=round((true_hits / in_scope_total) * 100.0, 1),
        llm_call_reduction_pct=round((hits / n) * 100.0, 1),
        avg_latency_ms=round(total_latency_ms / n, 1),
        avg_cache_hit_latency_ms=round(float(np.mean(hit_latencies_ms)) if hit_latencies_ms else 0.0, 3),
    )
    return row, caught_by_negation


def run_sweep(settings: Settings | None = None, llm_sample_size: int = 10) -> dict[str, object]:
    """Run full threshold sweep, measure real LLM latency, and write JSON/Markdown reports."""
    cfg = settings or Settings()
    console = Console()
    faqs = json.loads(cfg.faqs_path.read_text(encoding="utf-8"))
    test_items = json.loads(cfg.test_questions_path.read_text(encoding="utf-8"))

    console.print(f"[bold cyan]Loading embedder:[/bold cyan] {cfg.embedding_model}")
    embedder = Embedder(cfg.embedding_model)

    faq_vectors = embedder.encode([item["question"] for item in faqs])

    # Measure embedding + FAISS lookup latency per query accurately.
    test_vectors_list = []
    embed_latencies_ms = []
    for item in test_items:
        t0 = time.perf_counter()
        vec = embedder.encode_one(item["question"])
        embed_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        test_vectors_list.append(vec)
    test_vectors = np.vstack(test_vectors_list)
    avg_embed_ms = float(np.mean(embed_latencies_ms))

    llm = LLMClient(cfg)
    if cfg.llm_provider == "ollama" and not llm.is_ollama_available():
        raise RuntimeError(
            f"Ollama is not reachable at {cfg.ollama_base_url}. "
            "Start it with `ollama serve`, or set LLM_PROVIDER=local-faq-fallback in .env."
        )

    sample_qs = [test_items[i]["question"] for i in range(0, len(test_items), max(1, len(test_items) // llm_sample_size))][:llm_sample_size]
    console.print(f"[bold cyan]Benchmarking real LLM latency on {len(sample_qs)} sample queries ({cfg.llm_provider})...[/bold cyan]")
    avg_llm_ms, provider_label = measure_real_llm_latency(llm, sample_qs)
    console.print(f"[green]Measured average LLM call latency:[/green] {avg_llm_ms:.1f} ms ({provider_label})")
    console.print(f"[green]Measured average embed latency:[/green] {avg_embed_ms:.2f} ms")

    guarded_rows: list[SweepRow] = []
    unguarded_rows: list[SweepRow] = []
    negation_examples_by_t: dict[str, list[dict[str, object]]] = {}

    for t in THRESHOLDS:
        g_row, caught = evaluate_threshold(
            faqs=faqs,
            faq_vectors=faq_vectors,
            test_items=test_items,
            test_vectors=test_vectors,
            dimension=embedder.dimension,
            threshold=t,
            avg_llm_ms=avg_llm_ms,
            enable_negation_guard=True,
        )
        # Adjust avg_latency_ms to include measured embedding cost per query (search loop used precomputed vectors).
        g_row.avg_latency_ms = round(g_row.avg_latency_ms + avg_embed_ms, 1)
        g_row.avg_cache_hit_latency_ms = round(g_row.avg_cache_hit_latency_ms + avg_embed_ms, 2)
        guarded_rows.append(g_row)
        negation_examples_by_t[f"{t:.2f}"] = caught

        u_row, _ = evaluate_threshold(
            faqs=faqs,
            faq_vectors=faq_vectors,
            test_items=test_items,
            test_vectors=test_vectors,
            dimension=embedder.dimension,
            threshold=t,
            avg_llm_ms=avg_llm_ms,
            enable_negation_guard=False,
        )
        u_row.avg_latency_ms = round(u_row.avg_latency_ms + avg_embed_ms, 1)
        u_row.avg_cache_hit_latency_ms = round(u_row.avg_cache_hit_latency_ms + avg_embed_ms, 2)
        unguarded_rows.append(u_row)

    # Pick best threshold: zero (or minimal) false hits, then highest true hits.
    best = min(guarded_rows, key=lambda r: (r.false_hits, -r.true_hits, -r.hit_rate_pct))

    table = Table(title="Threshold Sweep (With Negation + PII Guards)")
    for col in ("Threshold", "Hits", "True Hits", "False Hits", "Hit Rate %", "In-Scope Recall %", "Avg Latency (ms)"):
        table.add_column(col, justify="right")
    for r in guarded_rows:
        table.add_row(
            f"{r.threshold:.2f}",
            str(r.hits),
            str(r.true_hits),
            str(r.false_hits),
            f"{r.hit_rate_pct:.1f}%",
            f"{r.in_scope_recall_pct:.1f}%",
            f"{r.avg_latency_ms:.1f}",
        )
    console.print(table)

    payload = {
        "embedding_model": cfg.embedding_model,
        "llm_provider": provider_label,
        "baseline_avg_llm_latency_ms": round(avg_llm_ms, 1),
        "avg_embed_latency_ms": round(avg_embed_ms, 2),
        "recommended_threshold": best.threshold,
        "recommended_summary": asdict(best),
        "guarded_sweep": [asdict(r) for r in guarded_rows],
        "unguarded_sweep": [asdict(r) for r in unguarded_rows],
        "negation_guard_caught_at_recommended": negation_examples_by_t[f"{best.threshold:.2f}"],
    }

    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    (cfg.results_dir / "threshold_sweep.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_markdown_report(cfg.results_dir / "threshold_sweep.md", payload, guarded_rows, unguarded_rows, best)
    return payload


def _write_markdown_report(
    out_path: Path,
    payload: dict[str, object],
    guarded: list[SweepRow],
    unguarded: list[SweepRow],
    best: SweepRow,
) -> None:
    lines = [
        "# Threshold Sweep Report",
        "",
        f"- **Embedding model:** `{payload['embedding_model']}`",
        f"- **LLM backend benchmarked:** `{payload['llm_provider']}`",
        f"- **Uncached baseline average latency:** `{payload['baseline_avg_llm_latency_ms']} ms`",
        f"- **Recommended threshold:** `{best.threshold:.2f}` "
        f"(Hit rate `{best.hit_rate_pct:.1f}%`, `{best.false_hits}` false hits, "
        f"avg latency `{best.avg_latency_ms} ms`, cache-hit latency `{best.avg_cache_hit_latency_ms} ms`)",
        "",
        "## Guarded Sweep (Negation Guard + PII Guard Enabled)",
        "",
        "| Threshold | Hits / 100 | True Hits | False Hits | Hit Rate | In-Scope Recall (of 60) | Avg Latency (ms) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in guarded:
        lines.append(
            f"| {r.threshold:.2f} | {r.hits} | {r.true_hits} | {r.false_hits} | "
            f"{r.hit_rate_pct:.1f}% | {r.in_scope_recall_pct:.1f}% | {r.avg_latency_ms:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Ablation: Without Negation Guard",
            "",
            "| Threshold | Hits / 100 | True Hits | False Hits |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )
    for r in unguarded:
        lines.append(f"| {r.threshold:.2f} | {r.hits} | {r.true_hits} | {r.false_hits} |")

    caught = payload["negation_guard_caught_at_recommended"]
    if isinstance(caught, list) and caught:
        lines.extend(["", f"## Examples Caught by Negation Guard at Threshold {best.threshold:.2f}", ""])
        for ex in caught:
            lines.append(
                f"- **{ex['id']}**: `{ex['query']}` matched `{ex['matched_faq_id']}` "
                f"(`{ex['matched_faq_question']}`) at cosine `{ex['similarity']}` -> **blocked** ({ex['reason']})"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_sweep()
