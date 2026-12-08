"""One authenticated front door for the local models, so a single public URL (a Cloudflare
tunnel, Tailscale Funnel, ...) can expose them safely.

    GET  /health                       no key needed: {"ok": true} only (for uptime checks)
    GET  /status                       key needed: what is up behind the gateway
    *    /speech/...   ->  the speech service   (cubespeech.server, default http://127.0.0.1:8001)
    WS   /speech/ws/listen
    *    /llm/...      ->  the llama.cpp server (OpenAI-compatible, default http://127.0.0.1:8080)

Every request except /health must carry the key: `Authorization: Bearer <key>` (HTTP and
WebSocket) or `?key=<key>` (WebSocket clients that cannot set headers). Without
CUBEMODELS_API_KEY set the gateway refuses to start: it is never an open proxy.

    CUBEMODELS_API_KEY   required
    CUBEMODELS_SPEECH    default http://127.0.0.1:8001
    CUBEMODELS_LLM       default http://127.0.0.1:8080

    .venv/bin/uvicorn cubespeech.gateway:app --host 127.0.0.1 --port 8787
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager

import httpx
import websockets
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse

log = logging.getLogger("cubemodels.gateway")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

KEY = os.environ.get("CUBEMODELS_API_KEY", "").strip()
UPSTREAM = {"speech": os.environ.get("CUBEMODELS_SPEECH", "http://127.0.0.1:8001").rstrip("/"),
            "llm": os.environ.get("CUBEMODELS_LLM", "http://127.0.0.1:8080").rstrip("/")}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length", "authorization"}
if len(KEY) < 24:
    raise SystemExit("CUBEMODELS_API_KEY must be set (at least 24 characters); refusing to start an open proxy")

client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global client
    client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0))
    yield
    await client.aclose()


app = FastAPI(title="CubeVision local models gateway", lifespan=lifespan, docs_url=None, redoc_url=None,
              openapi_url=None)


def allowed(headers, query) -> bool:
    auth = headers.get("authorization", "")
    given = auth[7:].strip() if auth.lower().startswith("bearer ") else (query.get("key") or "")
    return bool(given) and hmac.compare_digest(given.encode(), KEY.encode())


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/status")
async def status(request: Request):
    if not allowed(request.headers, request.query_params):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    out: dict = {}
    for name, path in (("speech", "/health"), ("llm", "/v1/models")):
        try:
            r = await client.get(UPSTREAM[name] + path, timeout=4.0)
            out[name] = r.json() if r.status_code == 200 else {"error": r.status_code}
        except Exception as e:
            out[name] = {"error": type(e).__name__}
    return out


@app.api_route("/{service}/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy(service: str, path: str, request: Request):
    if not allowed(request.headers, request.query_params):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    if service not in UPSTREAM:
        return JSONResponse({"error": "not found"}, status_code=404)
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    params = [(k, v) for k, v in request.query_params.multi_items() if k != "key"]
    req = client.build_request(request.method, f"{UPSTREAM[service]}/{path}", headers=headers, params=params,
                               content=await request.body())
    try:
        up = await client.send(req, stream=True)
    except Exception as e:
        return JSONResponse({"error": f"{service} is not reachable ({type(e).__name__})"}, status_code=502)
    out_headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP and k.lower() != "content-encoding"}

    async def body():
        try:
            async for chunk in up.aiter_raw():
                yield chunk
        finally:
            await up.aclose()
    if "text/event-stream" in up.headers.get("content-type", ""):
        return StreamingResponse(body(), status_code=up.status_code, headers=out_headers)
    data = b"".join([c async for c in body()])
    return Response(data, status_code=up.status_code, headers=out_headers)


@app.websocket("/speech/{path:path}")
async def ws_proxy(ws: WebSocket, path: str):
    if not allowed(ws.headers, ws.query_params):
        await ws.close(code=4401)
        return
    await ws.accept()
    url = UPSTREAM["speech"].replace("http", "ws", 1) + "/" + path
    try:
        async with websockets.connect(url, max_size=None) as up:
            async def down():
                async for m in up:
                    if isinstance(m, bytes):
                        await ws.send_bytes(m)
                    else:
                        await ws.send_text(m)

            async def upward():
                while True:
                    m = await ws.receive()
                    if m.get("type") == "websocket.disconnect":
                        return
                    if m.get("bytes") is not None:
                        await up.send(m["bytes"])
                    elif m.get("text") is not None:
                        await up.send(m["text"])
            done, pending = await asyncio.wait([asyncio.create_task(down()), asyncio.create_task(upward())],
                                               return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as e:
        log.warning("speech websocket proxy: %s", type(e).__name__)
    finally:
        try:
            await ws.close()
        except Exception:
            pass
