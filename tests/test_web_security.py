"""Security and web UI regression tests for Project 1."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.bot import SemanticCacheBot
from src.cache_store import FaissSemanticCache
from src.config import Settings
from src.web.app import create_app
from src.web.security import AppDatabase, hash_password, verify_password
from tests.test_semantic_cache import FakeEmbedder, StubLLM


def _make_client(tmp_path: Path, rate_limit: int = 30) -> TestClient:
    cfg = Settings(
        similarity_threshold=0.85,
        log_path=tmp_path / "requests.jsonl",
        db_path=tmp_path / "app.db",
        session_secret="test-secret-key-32-bytes-minimum!",
        demo_customer_password="cust-secret-pass",
        demo_admin_password="adm-secret-pass",
        rate_limit_per_minute=rate_limit,
        debug=False,
    )
    embedder = FakeEmbedder()
    cache = FaissSemanticCache(dimension=embedder.dimension, default_ttl_days=7)
    bot = SemanticCacheBot(settings=cfg, embedder=embedder, cache=cache, llm=StubLLM())
    bot.seed_faqs()
    db = AppDatabase(cfg.db_path)
    app = create_app(settings=cfg, bot=bot, db=db)
    return TestClient(app)


def test_pbkdf2_password_hashing_and_constant_time_verify() -> None:
    hashed = hash_password("S3curePass!2026")
    assert hashed.startswith("pbkdf2_sha256$")
    assert verify_password("S3curePass!2026", hashed)
    assert not verify_password("wrong", hashed)


def test_security_headers_and_disabled_docs(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.get("/")
    assert res.status_code == 200
    assert "Content-Security-Policy" in res.headers
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
    assert client.get("/docs").status_code == 404
    assert client.get("/.env").status_code == 404


def test_admin_route_requires_auth_and_role(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    assert client.get("/api/admin/logs").status_code == 401
    assert client.post("/api/admin/cache/clear").status_code == 401

    # Customer cannot access admin endpoints (403)
    login_c = client.post("/api/auth/login", json={"email": "customer@zonmart.example", "password": "cust-secret-pass"})
    assert login_c.status_code == 200
    assert client.get("/api/admin/logs").status_code == 403

    # Admin can access admin endpoints (200)
    login_a = client.post("/api/auth/login", json={"email": "admin@zonmart.example", "password": "adm-secret-pass"})
    assert login_a.status_code == 200
    assert client.get("/api/admin/logs").status_code == 200
    assert client.post("/api/admin/cache/clear").status_code == 200


def test_cors_blocks_unlisted_origin_and_rate_limiter_enforces_429(tmp_path: Path) -> None:
    client = _make_client(tmp_path, rate_limit=5)
    res = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in res.headers

    # Exceed 5 requests/minute limit
    for _ in range(4):
        assert client.get("/api/health").status_code == 200
    blocked = client.get("/api/health")
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers


def test_pages_no_broken_links_and_custom_404(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    for route in ("/", "/architecture", "/login", "/static/favicon.svg", "/static/styles.css", "/static/app.js"):
        assert client.get(route).status_code == 200
    missing = client.get("/non-existent-route")
    assert missing.status_code == 404
    assert "404" in missing.text
