"""FAISS-backed semantic cache store with TTL metadata and safe JSON persistence."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np


@dataclass
class CacheEntry:
    """A single cached question-answer entry."""

    entry_id: str
    question: str
    answer: str
    faq_id: str
    created_at: float
    ttl_seconds: float


@dataclass(frozen=True)
class CacheLookupResult:
    """Nearest-neighbor lookup output from the semantic cache."""

    entry: CacheEntry | None
    similarity: float


class FaissSemanticCache:
    """Vector cache using FAISS IndexFlatIP over L2-normalized vectors."""

    def __init__(self, dimension: int, default_ttl_days: int = 7) -> None:
        self.dimension = dimension
        self.default_ttl_seconds = float(default_ttl_days * 86400)
        self._index = faiss.IndexFlatIP(dimension)
        self._entries: list[CacheEntry] = []

    def __len__(self) -> int:
        return len(self._entries)

    def add(
        self,
        vector: np.ndarray,
        question: str,
        answer: str,
        faq_id: str = "custom",
        ttl_seconds: float | None = None,
        created_at: float | None = None,
    ) -> CacheEntry:
        """Insert a normalized vector and its QA metadata into the cache."""
        vec = np.asarray(vector, dtype=np.float32).reshape(1, self.dimension)
        faiss.normalize_L2(vec)
        entry = CacheEntry(
            entry_id=f"entry_{len(self._entries) + 1:04d}",
            question=question,
            answer=answer,
            faq_id=faq_id,
            created_at=time.time() if created_at is None else created_at,
            ttl_seconds=self.default_ttl_seconds if ttl_seconds is None else float(ttl_seconds),
        )
        self._index.add(vec)
        self._entries.append(entry)
        return entry

    def seed_batch(self, vectors: np.ndarray, items: list[dict[str, str]], ttl_seconds: float | None = None) -> None:
        """Bulk-load normalized vectors and FAQ dicts into the cache."""
        if not items:
            return
        vecs = np.asarray(vectors, dtype=np.float32).copy()
        faiss.normalize_L2(vecs)
        now = time.time()
        ttl = self.default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        self._index.add(vecs)
        for item in items:
            self._entries.append(
                CacheEntry(
                    entry_id=f"entry_{len(self._entries) + 1:04d}",
                    question=item["question"],
                    answer=item["answer"],
                    faq_id=item.get("faq_id", "custom"),
                    created_at=now,
                    ttl_seconds=ttl,
                )
            )

    def search(self, query_vector: np.ndarray, top_k: int = 1) -> list[CacheLookupResult]:
        """Return top-k nearest entries sorted by cosine similarity descending."""
        if len(self._entries) == 0:
            return []
        k = min(top_k, len(self._entries))
        vec = np.asarray(query_vector, dtype=np.float32).reshape(1, self.dimension)
        faiss.normalize_L2(vec)
        scores, indices = self._index.search(vec, k)
        results: list[CacheLookupResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(CacheLookupResult(entry=self._entries[int(idx)], similarity=float(score)))
        return results

    def list_entries(self) -> list[dict[str, object]]:
        """Return serialized metadata for all cached entries."""
        return [asdict(e) for e in self._entries]

    def delete_entry(self, entry_id: str) -> bool:
        """Delete an entry by ID and rebuild the FAISS index cleanly."""
        keep_idx = [i for i, e in enumerate(self._entries) if e.entry_id != entry_id]
        if len(keep_idx) == len(self._entries):
            return False
        new_index = faiss.IndexFlatIP(self.dimension)
        if keep_idx:
            vectors = np.vstack([self._index.reconstruct(i) for i in keep_idx]).astype(np.float32)
            new_index.add(vectors)
        self._index = new_index
        self._entries = [self._entries[i] for i in keep_idx]
        return True

    def save(self, directory: Path) -> None:
        """Persist FAISS index and UTF-8 JSON metadata without pickle."""
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "cache.faiss"))
        payload = [asdict(e) for e in self._entries]
        (directory / "entries.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path, default_ttl_days: int = 7) -> FaissSemanticCache:
        """Load FAISS index and JSON metadata from disk."""
        index = faiss.read_index(str(directory / "cache.faiss"))
        raw_entries = json.loads((directory / "entries.json").read_text(encoding="utf-8"))
        store = cls(dimension=index.d, default_ttl_days=default_ttl_days)
        store._index = index
        store._entries = [CacheEntry(**item) for item in raw_entries]
        return store
