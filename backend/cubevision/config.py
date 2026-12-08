"""Environment: API keys come from a `.env` file found by searching upward from backend/.

Real environment variables always win over the file. Set CUBEVISION_NO_DOTENV=1 to skip it
(the test suite does, so unit tests never touch real services).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger("cubevision")
BACKEND_DIR = Path(__file__).resolve().parent.parent


def load_env() -> Path | None:
    if os.environ.get("CUBEVISION_NO_DOTENV") == "1":
        return None
    try:
        from dotenv import load_dotenv
    except ImportError:
        return None
    for d in (BACKEND_DIR, *BACKEND_DIR.parents):
        p = d / ".env"
        if p.is_file():
            load_dotenv(p, override=False)
            log.info("Loaded environment from %s", p)   # path only, never values
            return p
    return None


def allow_large_ws_headers(limit: int = 1 << 20) -> None:
    """Let WebSocket handshakes carry big headers.

    Browsers send every cookie set on `localhost` (by any dev server on any port) with the
    handshake. The `websockets` library reads header lines up to 8 KB and past that the
    handshake never gets an answer, so the web page sits on "Connecting…" forever (Firefox
    also queues every later WebSocket to the host behind the stuck one).
    """
    os.environ.setdefault("WEBSOCKETS_MAX_LINE_LENGTH", str(limit))
    try:  # already imported (uvicorn loads it before the app): raise the limit in place
        import websockets.http11 as http11
        http11.MAX_LINE_LENGTH = max(http11.MAX_LINE_LENGTH, limit)
    except Exception:  # pragma: no cover - other ws implementation
        pass


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()
