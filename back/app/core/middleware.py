"""Pure-ASGI middleware: CSRF origin verification and security headers."""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.errors import error_body

UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _origin_of(url: str) -> str | None:
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return None
    return f"{parts.scheme}://{parts.netloc}".lower()


class OriginCheckMiddleware:
    """Reject state-changing requests sent by a browser from an unknown origin.

    The session cookie is SameSite=Lax, which already stops cross-site form posts;
    this check (OWASP "verify origin with standard headers") additionally blocks
    same-site attackers such as a compromised sibling subdomain. Requests without
    Origin/Referer (curl, server-to-server) carry no ambient browser cookies of the
    victim and are allowed through to normal authentication.
    """

    def __init__(self, app: ASGIApp, allowed_origins: Iterable[str]):
        self.app = app
        self.allowed = {origin.lower().rstrip("/") for origin in allowed_origins}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] in UNSAFE_METHODS:
            headers = Headers(scope=scope)
            origin = headers.get("origin")
            if origin is None and headers.get("referer"):
                origin = _origin_of(headers["referer"])
            if origin is not None:
                origin = origin.lower().rstrip("/")
                own_origin = f"{scope.get('scheme', 'http')}://{headers.get('host', '')}".lower()
                if origin not in self.allowed and origin != own_origin:
                    response = JSONResponse(
                        status_code=403,
                        content=error_body(
                            "ORIGIN_NOT_ALLOWED", "This request was blocked for your security."
                        ),
                    )
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp, https_only: bool = False):
        self.app = app
        # Sent only when the deployment is HTTPS (COOKIE_SECURE=true): on plain HTTP it would be ignored,
        # and on a development machine it must not pin "localhost" to HTTPS.
        self.https_only = https_only

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("X-Frame-Options", "DENY")
                # Keeps app URLs (and anything in their query strings) out of Referer headers.
                headers.setdefault("Referrer-Policy", "no-referrer")
                if self.https_only:
                    headers.setdefault("Strict-Transport-Security", "max-age=31536000")
                if path.startswith("/api/"):
                    # API responses contain personal and business data.
                    headers.setdefault("Cache-Control", "no-store")
            await send(message)

        await self.app(scope, receive, send_with_headers)
