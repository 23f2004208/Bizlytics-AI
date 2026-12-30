"""Serve the built web app from the API process (single-origin deployments).

With ``FRONTEND_DIST_DIR`` pointing at ``frontend/dist``, one process serves both the
API and the app. The browser then talks to a single origin: the session cookie is
first-party, no CORS is involved, and there is one thing to deploy.

* ``/assets/*`` — Vite's content-hashed files, cached for a year.
* any other path that is a file in the build — served as it is (favicon, theme script).
* everything else — ``index.html``, so client-side routes such as ``/dashboard`` work
  on reload. Unknown ``/api/*`` paths stay JSON 404s.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import Scope

# Scripts only from this origin (index.html has no inline script), so injected markup cannot run code.
# React sets inline style attributes, hence 'unsafe-inline' for styles only.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "font-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; "
    "frame-ancestors 'none'"
)
HTML_HEADERS = {"Cache-Control": "no-cache", "Content-Security-Policy": CONTENT_SECURITY_POLICY}


class HashedAssets(StaticFiles):
    """Vite names these files by content hash, so a given URL never changes."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def mount_frontend(app: FastAPI, dist_dir: str) -> None:
    root = Path(dist_dir).resolve()
    index = root / "index.html"
    if not index.is_file():
        raise RuntimeError(
            f"FRONTEND_DIST_DIR is set to {root}, but there is no index.html there. Run `npm run build` in frontend/."
        )
    if (root / "assets").is_dir():
        app.mount("/assets", HashedAssets(directory=root / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def web_app(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise StarletteHTTPException(status_code=404, detail="Not Found")
        candidate = (root / path).resolve()
        # resolve() collapses any "..", and the build folder must still contain the result.
        if path and candidate.is_file() and candidate.is_relative_to(root) and candidate != index:
            return FileResponse(candidate)
        return FileResponse(index, headers=HTML_HEADERS)
