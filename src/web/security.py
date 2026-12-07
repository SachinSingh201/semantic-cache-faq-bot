"""Security helpers: PBKDF2 password hashing, signed sessions, SQLite store, rate limiting, and headers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import sqlite3
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


def sanitize_text(value: str, max_len: int = 400) -> str:
    """Strip unsafe control characters and trim whitespace."""
    cleaned = _CTRL_CHARS_RE.sub("", value).strip()
    return cleaned[:max_len]


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    used_salt = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), used_salt, 210_000)
    return f"pbkdf2_sha256${base64.b64encode(used_salt).decode('ascii')}${base64.b64encode(digest).decode('ascii')}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a PBKDF2-HMAC-SHA256 stored hash."""
    try:
        scheme, salt_b64, digest_b64 = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(digest_b64.encode("ascii"))
    except Exception:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 210_000)
    return hmac.compare_digest(candidate, expected)


def create_session_token(email: str, role: str, secret: str, ttl_seconds: int = 3600 * 8) -> str:
    """Create an HMAC-SHA256 signed session token with expiration."""
    payload = {"email": email, "role": role, "exp": int(time.time()) + ttl_seconds}
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(secret.encode("utf-8"), b64_payload.encode("ascii"), hashlib.sha256).digest()
    b64_sig = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{b64_payload}.{b64_sig}"


def verify_session_token(token: str, secret: str) -> dict[str, object] | None:
    """Verify HMAC signature and expiration of a session token."""
    try:
        b64_payload, b64_sig = token.split(".", 1)
        expected_sig = hmac.new(secret.encode("utf-8"), b64_payload.encode("ascii"), hashlib.sha256).digest()
        expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
        if not hmac.compare_digest(b64_sig, expected_b64):
            return None
        padded = b64_payload + "=" * (-len(b64_payload) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


@dataclass(frozen=True)
class AuthUser:
    """Authenticated principal extracted from signed HTTP-only cookie."""

    email: str
    role: str
    display_name: str


class AppDatabase:
    """Parameterized SQLite database for users and request audit telemetry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    user_email TEXT NOT NULL,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    tokens_used INTEGER NOT NULL,
                    guard_triggered TEXT
                )
                """
            )

    def seed_demo_users(self, customer_password: str, admin_password: str) -> None:
        """Upsert demo customer and admin accounts using PBKDF2 hashes."""
        accounts = [
            ("customer@zonmart.example", "Aarav Mehta (Customer)", "customer", customer_password),
            ("admin@zonmart.example", "Support Operations Admin", "admin", admin_password),
        ]
        now = time.time()
        with self._connect() as conn:
            for email, name, role, pwd in accounts:
                row = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
                pwd_hash = hash_password(pwd)
                if row is None:
                    conn.execute(
                        "INSERT INTO users (email, display_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                        (email, name, role, pwd_hash, now),
                    )
                else:
                    conn.execute(
                        "UPDATE users SET display_name = ?, role = ?, password_hash = ? WHERE email = ?",
                        (name, role, pwd_hash, email),
                    )

    def authenticate(self, email: str, password: str) -> AuthUser | None:
        """Verify credentials via parameterized SQL and PBKDF2 constant-time comparison."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT email, display_name, role, password_hash FROM users WHERE email = ?",
                (email.strip().lower(),),
            ).fetchone()
        if row is None or not verify_password(password, str(row["password_hash"])):
            return None
        return AuthUser(email=str(row["email"]), role=str(row["role"]), display_name=str(row["display_name"]))

    def get_user(self, email: str) -> AuthUser | None:
        """Fetch user metadata without password hash."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT email, display_name, role FROM users WHERE email = ?",
                (email.strip().lower(),),
            ).fetchone()
        if row is None:
            return None
        return AuthUser(email=str(row["email"]), role=str(row["role"]), display_name=str(row["display_name"]))

    def log_query(
        self,
        *,
        user_email: str,
        question: str,
        status: str,
        similarity: float,
        latency_ms: float,
        tokens_used: int,
        guard_triggered: str | None,
    ) -> None:
        """Record a query event using parameterized SQL."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_logs (created_at, user_email, question, status, similarity, latency_ms, tokens_used, guard_triggered)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), user_email, question, status, similarity, latency_ms, tokens_used, guard_triggered),
            )

    def recent_logs(self, limit: int = 30) -> list[dict[str, object]]:
        """Return recent query telemetry for admin console."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, user_email, question, status, similarity, latency_ms, tokens_used, guard_triggered FROM query_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.time()
        q = self._hits[key]
        cutoff = now - self.window_seconds
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= self.max_requests:
            retry = max(1, int(self.window_seconds - (now - q[0])))
            return False, retry
        q.append(now)
        return True, 0


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach strict HTTP security headers and enforce API rate limits."""

    def __init__(self, app, *, api_limiter: SlidingWindowRateLimiter, login_limiter: SlidingWindowRateLimiter) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.api_limiter = api_limiter
        self.login_limiter = login_limiter

    async def dispatch(self, request: Request, call_next: Callable) -> Response:  # type: ignore[type-arg]
        client_ip = request.client.host if request.client else "unknown"
        path = request.url.path

        if path == "/api/auth/login" and request.method == "POST":
            allowed, retry = self.login_limiter.check(f"login:{client_ip}")
            if not allowed:
                return Response(
                    content=json.dumps({"detail": "Too many login attempts. Please try again shortly."}),
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": str(retry)},
                )
        elif path.startswith("/api/"):
            allowed, retry = self.api_limiter.check(f"api:{client_ip}")
            if not allowed:
                return Response(
                    content=json.dumps({"detail": "Rate limit exceeded. Please wait before sending more requests."}),
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": str(retry)},
                )

        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP_HEADER
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response
