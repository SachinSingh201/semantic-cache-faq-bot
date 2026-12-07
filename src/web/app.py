"""Hardened FastAPI application for Project 1 (Semantic Cache FAQ Bot)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.bot import SemanticCacheBot
from src.cache_store import FaissSemanticCache
from src.config import Settings
from src.embedder import Embedder
from src.llm_client import LLMClient, LLMResponse
from src.web.security import (
    AppDatabase,
    AuthUser,
    SecurityHeadersMiddleware,
    SlidingWindowRateLimiter,
    create_session_token,
    sanitize_text,
    verify_session_token,
)

WEB_DIR = Path(__file__).resolve().parent
SESSION_COOKIE = "zm_cache_session"


class AskRequest(BaseModel):
    """Validated user FAQ request."""

    question: str = Field(min_length=2, max_length=400)
    threshold: float = Field(default=0.85, ge=0.5, le=0.99)
    preference: Literal["concise", "detailed", "hinglish"] = "concise"


class LoginRequest(BaseModel):
    """Validated login credentials."""

    email: str = Field(min_length=3, max_length=120)
    password: str = Field(min_length=1, max_length=120)


class ResilientLLM:
    """Uses configured LLM provider when available, falling back cleanly if local Ollama is stopped."""

    def __init__(self, settings: Settings) -> None:
        self.client = LLMClient(settings)
        self.fallback_client = LLMClient(settings.model_copy(update={"llm_provider": "local-faq-fallback"}))

    def generate(
        self,
        question: str,
        preference: str = "concise",
        order_context: str | None = None,
        policy_context: str | None = None,
    ) -> LLMResponse:
        if self.client.settings.llm_provider == "ollama" and not self.client.is_ollama_available():
            return self.fallback_client.generate(
                question, preference=preference, order_context=order_context, policy_context=policy_context
            )
        try:
            return self.client.generate(
                question, preference=preference, order_context=order_context, policy_context=policy_context
            )
        except Exception:
            return self.fallback_client.generate(
                question, preference=preference, order_context=order_context, policy_context=policy_context
            )


def _load_sweep_data(settings: Settings) -> dict[str, object]:
    sweep_file = settings.results_dir / "threshold_sweep.json"
    if sweep_file.exists():
        return json.loads(sweep_file.read_text(encoding="utf-8"))
    return {"recommended_summary": None, "guarded_sweep": [], "unguarded_sweep": []}


def create_app(
    settings: Settings | None = None,
    bot: SemanticCacheBot | None = None,
    db: AppDatabase | None = None,
) -> FastAPI:
    """Build and configure the hardened FastAPI app."""
    cfg = settings or Settings()
    app_db = db or AppDatabase(cfg.db_path)
    app_db.seed_demo_users(cfg.demo_customer_password, cfg.demo_admin_password)

    if bot is None:
        embedder = Embedder(cfg.embedding_model)
        cache = FaissSemanticCache(dimension=embedder.dimension, default_ttl_days=cfg.cache_ttl_days)
        active_bot = SemanticCacheBot(settings=cfg, embedder=embedder, cache=cache, llm=ResilientLLM(cfg))
    else:
        active_bot = bot

    app = FastAPI(
        title="ZonMart Semantic Cache FAQ Bot",
        docs_url="/docs" if cfg.debug else None,
        redoc_url="/redoc" if cfg.debug else None,
        openapi_url="/openapi.json" if cfg.debug else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.add_middleware(
        SecurityHeadersMiddleware,
        api_limiter=SlidingWindowRateLimiter(max_requests=cfg.rate_limit_per_minute, window_seconds=60),
        login_limiter=SlidingWindowRateLimiter(max_requests=10, window_seconds=60),
    )

    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))

    def get_optional_user(request: Request) -> AuthUser | None:
        token = request.cookies.get(SESSION_COOKIE)
        if not token:
            return None
        payload = verify_session_token(token, cfg.session_secret)
        if not payload:
            return None
        return app_db.get_user(str(payload.get("email", "")))

    def require_admin(user: AuthUser | None = Depends(get_optional_user)) -> AuthUser:
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
        if user.role != "admin":
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator role required.")
        return user

    @app.exception_handler(404)
    async def handle_404(request: Request, _exc: HTTPException) -> Response:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": "API endpoint not found."}, status_code=404)
        return templates.TemplateResponse(
            request=request,
            name="404.html",
            context={
                "page_title": "404 Not Found — ZonMart Semantic Cache",
                "page_description": "The requested page could not be found.",
                "active_nav": "",
                "current_user": get_optional_user(request),
            },
            status_code=404,
        )

    @app.exception_handler(500)
    async def handle_500(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Internal server error."}, status_code=500)

    @app.get("/", response_class=HTMLResponse)
    async def home_page(request: Request) -> HTMLResponse:
        sweep = _load_sweep_data(cfg)
        guarded = sweep.get("guarded_sweep", [])
        unguarded = sweep.get("unguarded_sweep", [])
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "page_title": "Home | ZonMart Semantic Cache Demo",
                "page_description": "A demo of a semantic cache for a support chatbot, using ZonMart.",
                "active_nav": "home",
                "current_user": get_optional_user(request),
                "summary": sweep.get("recommended_summary"),
                "sweep_rows": guarded,
                "pairs": list(zip(guarded, unguarded)),
                "cache_entries": len(active_bot.cache),
            },
        )

    @app.get("/architecture", response_class=HTMLResponse)
    async def architecture_page(request: Request) -> HTMLResponse:
        sweep = _load_sweep_data(cfg)
        guarded = sweep.get("guarded_sweep", [])
        unguarded = sweep.get("unguarded_sweep", [])
        return templates.TemplateResponse(
            request=request,
            name="architecture.html",
            context={
                "page_title": "Architecture & Benchmarks — ZonMart Semantic Cache",
                "page_description": "FAISS vector caching architecture, negation guard ablation study, and safety design.",
                "active_nav": "arch",
                "current_user": get_optional_user(request),
                "pairs": list(zip(guarded, unguarded)),
            },
        )

    @app.get("/login", response_class=HTMLResponse)
    async def login_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "page_title": "Sign In — ZonMart Semantic Cache",
                "page_description": "Sign in as a demo customer or administrator.",
                "active_nav": "login",
                "current_user": get_optional_user(request),
            },
        )

    @app.get("/admin", response_class=HTMLResponse)
    async def admin_page(request: Request, user: AuthUser | None = Depends(get_optional_user)) -> Response:
        if user is None:
            return HTMLResponse(
                content='<meta http-equiv="refresh" content="0; url=/login">',
                status_code=401,
            )
        if user.role != "admin":
            raise HTTPException(status_code=403, detail="Administrator role required.")
        return templates.TemplateResponse(
            request=request,
            name="admin.html",
            context={
                "page_title": "Admin Console — ZonMart Semantic Cache",
                "page_description": "Protected cache administration and SQLite query telemetry.",
                "active_nav": "admin",
                "current_user": user,
                "cache_entries": len(active_bot.cache),
                "logs": app_db.recent_logs(limit=25),
            },
        )

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "cache_entries": len(active_bot.cache)}

    @app.get("/api/sweep")
    async def get_sweep() -> dict[str, object]:
        return _load_sweep_data(cfg)

    @app.get("/api/cache")
    async def list_cache() -> dict[str, object]:
        return {"entries": active_bot.cache.list_entries(), "dimension": active_bot.embedder.dimension}

    @app.delete("/api/cache/{entry_id}")
    async def delete_cache_entry(entry_id: str) -> dict[str, object]:
        deleted = active_bot.cache.delete_entry(sanitize_text(entry_id, max_len=40))
        if not deleted:
            raise HTTPException(status_code=404, detail="Cache entry not found.")
        return {"deleted": True, "entries": len(active_bot.cache)}

    @app.post("/api/cache/clear")
    async def clear_public_cache() -> dict[str, object]:
        active_bot.cache = FaissSemanticCache(
            dimension=active_bot.embedder.dimension,
            default_ttl_days=cfg.cache_ttl_days,
        )
        return {"cleared": True, "entries": 0}

    @app.post("/api/auth/login")
    async def api_login(body: LoginRequest, response: Response) -> dict[str, str]:
        user = app_db.authenticate(sanitize_text(body.email, 120), body.password)
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
        token = create_session_token(user.email, user.role, cfg.session_secret)
        response.set_cookie(
            key=SESSION_COOKIE,
            value=token,
            httponly=True,
            samesite="lax",
            secure=cfg.cookie_secure,
            max_age=3600 * 8,
            path="/",
        )
        return {"email": user.email, "role": user.role, "display_name": user.display_name}

    @app.post("/api/auth/logout")
    async def api_logout(response: Response) -> dict[str, str]:
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"status": "signed_out"}

    @app.get("/api/auth/me")
    async def api_me(user: AuthUser | None = Depends(get_optional_user)) -> dict[str, object]:
        if user is None:
            return {"authenticated": False}
        return {"authenticated": True, "email": user.email, "role": user.role, "display_name": user.display_name}

    @app.post("/api/ask")
    async def api_ask(body: AskRequest, user: AuthUser | None = Depends(get_optional_user)) -> dict[str, object]:
        cleaned_q = sanitize_text(body.question, max_len=400)
        if len(cleaned_q) < 2:
            raise HTTPException(status_code=400, detail="Question must contain at least 2 valid characters.")
        reply = active_bot.ask(cleaned_q, threshold=body.threshold, preference=body.preference)
        app_db.log_query(
            user_email=user.email if user else "guest",
            question=cleaned_q,
            status=reply.status,
            similarity=reply.similarity,
            latency_ms=reply.latency_ms,
            tokens_used=reply.tokens_used,
            guard_triggered=reply.guard_triggered,
        )
        payload = asdict(reply)
        payload["cache_entries"] = len(active_bot.cache)
        return payload

    @app.get("/api/admin/logs")
    async def api_admin_logs(_admin: AuthUser = Depends(require_admin)) -> dict[str, object]:
        return {"logs": app_db.recent_logs(limit=50), "cache_entries": len(active_bot.cache)}

    @app.post("/api/admin/cache/clear")
    async def api_admin_clear(_admin: AuthUser = Depends(require_admin)) -> dict[str, object]:
        active_bot.cache = FaissSemanticCache(
            dimension=active_bot.embedder.dimension,
            default_ttl_days=cfg.cache_ttl_days,
        )
        return {"message": "Semantic cache cleared (0 entries). New questions will call the LLM first.", "entries": 0}

    return app


# Run with: uvicorn src.web.app:create_app --factory --host 0.0.0.0 --port 8001
