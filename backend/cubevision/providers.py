"""Local alternatives to the cloud models, and the routing between the two.

The coach uses three models: speech-to-text, text-to-speech and a language model. Each can
run in the cloud (ElevenLabs Scribe, ElevenLabs TTS, OpenAI) or on our own GPU machine
(Parakeet-TDT, Kokoro, Qwen on llama.cpp) behind `speech/cubespeech/gateway.py`:

    CUBEVISION_LOCAL_URL       the gateway's public URL. Default: DEFAULT_LOCAL_URL below. It can be
                               changed while running (the web app's settings, `{"type": "local",
                               "url": ...}` or POST /api/local); the choice is kept in
                               $CUBEVISION_DATA/local_models.json and wins over this variable.
    CUBEVISION_LOCAL_URL_CMD   optional shell command that prints the current URL (a quick
                               Cloudflare tunnel gets a new one on every restart), e.g.
                               "ssh loc cat cubevision-models/public_url". Run at start-up and
                               again whenever the gateway stops answering.
    CUBEVISION_LOCAL_KEY       the gateway's bearer key
    CUBEVISION_LOCAL_LLM_MODEL default qwen3.5-9b

Which one a session uses is a per-session setting (`stt`, `tts`, `llm`: "local" | "cloud").
When the chosen one is not available the other is used, and the snapshot says so
(`voice.providers`). `Routed*` are what the coach holds: they look the choice up per call.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import OrderedDict, deque
from typing import AsyncIterator, Awaitable, Callable

import httpx
import websockets

from pathlib import Path

from .config import BACKEND_DIR, env
from .eleven import estimate_seconds

log = logging.getLogger("cubevision.providers")

# The quick Cloudflare tunnel in front of the gateway right now. It gets a new address whenever
# that tunnel restarts: change it in the web app's settings (no restart needed).
DEFAULT_LOCAL_URL = "https://answered-switched-allocation-lemon.trycloudflare.com"
KINDS = ("stt", "tts", "llm")
LOCAL_NAMES = {"stt": "Parakeet-TDT 0.6B v2", "tts": "Kokoro-82M", "llm": "Qwen 3.5 9B"}
PRETTY = {"hexgrad/Kokoro-82M": "Kokoro-82M", "nvidia/parakeet-tdt-0.6b-v2": "Parakeet-TDT 0.6B v2"}
REFRESH_S = 10.0
Callback = Callable[[str], Awaitable[None]]


class LocalModels:
    """The gateway on the GPU machine: where it is, whether each model behind it is up."""

    def __init__(self, url: str = "", key: str = "", url_cmd: str = ""):
        self.url = url.rstrip("/")
        self.key = key
        self.url_cmd = url_cmd
        self.up = {k: False for k in KINDS}
        self.note = {k: "not checked yet" for k in KINDS}
        self.models = dict(LOCAL_NAMES)
        self.llm_model = env("CUBEVISION_LOCAL_LLM_MODEL") or "qwen3.5-9b"
        self.checked = 0.0
        self.failed_since: float | None = None
        self._http: httpx.AsyncClient | None = None
        self.tts = LocalTTS(self)
        self.llm = LocalLLM(self)

    @classmethod
    def from_env(cls) -> "LocalModels | None":
        """Set up when the gateway key is configured. Address: the one saved from the settings,
        else CUBEVISION_LOCAL_URL, else the built-in default."""
        key, cmd = env("CUBEVISION_LOCAL_KEY"), env("CUBEVISION_LOCAL_URL_CMD")
        if not key:
            return None
        self = cls(cls.saved_url() or cls.default_url(), key, cmd)
        return self

    @staticmethod
    def default_url() -> str:
        return (env("CUBEVISION_LOCAL_URL") or DEFAULT_LOCAL_URL).rstrip("/")

    @staticmethod
    def _store() -> Path:
        return Path(env("CUBEVISION_DATA") or BACKEND_DIR / "data") / "local_models.json"

    @classmethod
    def saved_url(cls) -> str:
        try:
            return str(json.loads(cls._store().read_text()).get("url") or "").rstrip("/")
        except Exception:
            return ""

    @staticmethod
    def clean_url(url: str) -> str | None:
        """A plain http(s) origin (optionally with a path), or None when it is not acceptable."""
        url = (url or "").strip().rstrip("/")
        m = re.fullmatch(r"https?://[A-Za-z0-9.-]+(?::\d{1,5})?(?:/[A-Za-z0-9._~/-]*)?", url)
        return url if m and len(url) <= 200 else None

    async def set_url(self, url: str, save: bool = True) -> bool:
        """Point at another gateway address now ("" = back to the default). False if not acceptable."""
        new = self.default_url() if not (url or "").strip() else self.clean_url(url)
        if new is None:
            return False
        if save:
            try:
                p = self._store()
                p.parent.mkdir(parents=True, exist_ok=True)
                if new == self.default_url():
                    p.unlink(missing_ok=True)
                else:
                    p.write_text(json.dumps({"url": new}))
            except Exception:
                log.exception("could not save the local models address")
        if new != self.url:
            log.info("local models URL set to %s", new)
        self.url, self.failed_since = new, None
        for k in KINDS:
            self.up[k], self.note[k] = False, "checking"
        await self.refresh()
        return True

    def view(self) -> dict:
        ok = any(self.up.values())
        return {"url": self.url, "default": self.default_url(), "configured": True, "ok": ok,
                "note": "" if ok else next((n for n in self.note.values() if n), "unreachable")}

    @property
    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(headers={"Authorization": f"Bearer {self.key}"},
                                           timeout=httpx.Timeout(30, connect=5))
        return self._http

    def ok(self, kind: str) -> bool:
        return bool(self.url) and self.up.get(kind, False)

    def mark_down(self, kind: str, why: str) -> None:
        if self.up.get(kind):
            log.warning("local %s marked down: %s", kind, why)
        self.up[kind] = False
        self.note[kind] = why
        self.checked = 0.0              # re-check soon

    async def discover_url(self) -> None:
        if not self.url_cmd:
            return
        try:
            p = await asyncio.create_subprocess_shell(self.url_cmd, stdout=asyncio.subprocess.PIPE,
                                                      stderr=asyncio.subprocess.DEVNULL)
            out, _ = await asyncio.wait_for(p.communicate(), 15)
            m = re.search(r"https?://[^\s]+", out.decode(errors="replace"))
            if m and m.group(0).rstrip("/") != self.url:
                self.url = m.group(0).rstrip("/")
                log.info("local models URL is now %s", self.url)
        except Exception as e:
            log.warning("could not find the local models URL (%s)", type(e).__name__)

    async def refresh(self) -> bool:
        """Ask the gateway what is up. Returns True when anything changed."""
        before = (dict(self.up), self.url)
        self.checked = time.monotonic()
        if not self.url:
            await self.discover_url()
        err = ""
        if self.url:
            try:
                r = await self.http.get(self.url + "/status", timeout=6.0)
                if r.status_code == 200:
                    d = r.json()
                    sp, lm = d.get("speech") or {}, d.get("llm") or {}
                    self.up["stt"], self.up["tts"] = bool(sp.get("stt")), bool(sp.get("tts"))
                    self.up["llm"] = bool(lm.get("data"))
                    for kind, key in (("stt", "stt_model"), ("tts", "tts_model")):      # what is really loaded
                        if sp.get(key):
                            self.models[kind] = PRETTY.get(sp[key], str(sp[key]).split("/")[-1])
                    for k, good in (("stt", self.up["stt"]), ("tts", self.up["tts"]), ("llm", self.up["llm"])):
                        self.note[k] = "" if good else "still loading or stopped"
                    self.failed_since = None
                else:
                    err = "wrong key" if r.status_code == 401 else ("unreachable" if r.status_code >= 500
                                                                    else f"gateway answered {r.status_code}")
            except Exception as e:
                err = "unreachable"
                log.debug("local status failed: %s", e)
        else:
            err = "no address"
        if err:
            for k in KINDS:
                self.up[k], self.note[k] = False, err
            now = time.monotonic()
            self.failed_since = self.failed_since or now
            if self.url_cmd and now - self.failed_since > 20:      # the tunnel may have a new address
                self.failed_since = now
                await self.discover_url()
        return before != (dict(self.up), self.url)

    async def watch(self, on_change: Callable[[], Awaitable[None]] | None = None):
        """Background task: keep `up` current."""
        while True:
            try:
                if time.monotonic() - self.checked >= REFRESH_S and await self.refresh() and on_change:
                    await on_change()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("local models check failed")
            await asyncio.sleep(1.0)


# ------------------------------------------------------------------------------ text-to-speech
class LocalTTS:
    """Kokoro through the gateway. Same interface as eleven.ElevenTTS (a complete MP3 per line)."""
    audio_format = "mp3"

    def __init__(self, local: LocalModels, cache_size: int = 300):
        self.local = local
        self.cache: OrderedDict[str, bytes] = OrderedDict()
        self.seconds: dict[str, float] = {}
        self.cache_size = cache_size
        self.inflight: dict[str, asyncio.Future] = {}

    def duration(self, audio: bytes | None, text: str) -> float:
        return self.seconds.get(text) or estimate_seconds(text)

    def prefetch(self, text: str) -> None:
        if text in self.cache or text in self.inflight:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self.inflight[text] = asyncio.ensure_future(self._fetch(text))

    async def synth(self, text: str, sid: str | None = None) -> bytes | None:
        if text in self.cache:
            self.cache.move_to_end(text)
            return self.cache[text]
        fut = self.inflight.get(text)
        if fut is None or fut.get_loop() is not asyncio.get_running_loop():
            fut = self.inflight[text] = asyncio.ensure_future(self._fetch(text))
        return await asyncio.shield(fut)

    async def _fetch(self, text: str) -> bytes | None:
        t0 = time.perf_counter()
        try:
            r = await self.local.http.post(self.local.url + "/speech/tts", json={"text": text, "format": "mp3"},
                                           timeout=20.0)
            if r.status_code != 200 or not r.content:
                self.local.mark_down("tts", f"answered {r.status_code}")
                return None
            self.cache[text] = r.content
            try:
                self.seconds[text] = float(r.headers.get("x-audio-seconds") or 0) or estimate_seconds(text)
            except ValueError:
                pass
            while len(self.cache) > self.cache_size:
                old, _ = self.cache.popitem(last=False)
                self.seconds.pop(old, None)
            log.info("local TTS %.2fs for %d chars", time.perf_counter() - t0, len(text))
            return r.content
        except Exception as e:
            self.local.mark_down("tts", "unreachable")
            log.warning("local TTS error: %s", type(e).__name__)
            return None
        finally:
            self.inflight.pop(text, None)


# ------------------------------------------------------------------------------ language model
class LocalLLM:
    """Qwen on llama.cpp through the gateway (OpenAI chat completions). Same interface as
    llm.OpenAILLM: `stream()` yields ("text", delta) and ("tool", name, args)."""

    def __init__(self, local: LocalModels, temperature: float = 0.6, max_tokens: int = 300):
        self.local = local
        self.temperature, self.max_tokens = temperature, max_tokens
        self._warmed = -1e9

    @property
    def model(self) -> str:
        return self.local.llm_model

    def _body(self, instructions: str, messages: list[dict], tools: list[dict] | None, **extra) -> dict:
        body = {"model": self.model,
                "messages": [{"role": "system", "content": instructions}] +
                            [{"role": m["role"], "content": m["content"]} for m in messages],
                "max_tokens": self.max_tokens, "temperature": self.temperature,
                "chat_template_kwargs": {"enable_thinking": False}}       # thinking costs seconds per answer
        if tools:
            body["tools"] = [{"type": "function",
                              "function": {"name": t["name"], "description": t.get("description", ""),
                                           "parameters": t.get("parameters") or {"type": "object", "properties": {}}}}
                             for t in tools]
        body.update(extra)
        return body

    async def warm(self) -> None:
        now = time.monotonic()
        if now - self._warmed < 20:
            return
        self._warmed = now
        try:
            await self.local.http.get(self.local.url + "/llm/v1/models", timeout=5.0)
        except Exception:
            pass

    ROUTER = ("You route what someone said to their Rubik's cube voice coach while solving a cube. Decide "
              "whether they are asking the coach to DO one of these actions right now, or are just asking a "
              "question, thinking aloud or chatting.\n{tools}\n- none: a question about the cube or the "
              "solve, a comment, thanks, or anything that is not a request for one of the actions above.\n"
              "Speech recognition may have small errors; go with the likely meaning. When unsure, answer none.")

    async def _action(self, messages: list[dict], tools: list[dict]) -> str | None:
        """A small model is unreliable at deciding by itself to call a tool, so ask first, with
        the answer constrained to the tool names or "none" (about 0.1 s)."""
        names = [t["name"] for t in tools]
        said = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        coach = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
        system = self.ROUTER.format(tools="\n".join(f"- {t['name']}: {t.get('description', '')}" for t in tools))
        prompt = (f'The coach last said: "{coach[-300:]}"\n' if coach else "") + f'The person said: "{said}"'
        schema = {"type": "object", "properties": {"action": {"type": "string", "enum": names + ["none"]}},
                  "required": ["action"], "additionalProperties": False}
        body = self._body(system, [{"role": "user", "content": prompt}], None, temperature=0.0, max_tokens=20,
                          response_format={"type": "json_schema",
                                           "json_schema": {"name": "route", "schema": schema, "strict": True}})
        r = await self.local.http.post(self.local.url + "/llm/v1/chat/completions", json=body, timeout=15.0)
        if r.status_code != 200:
            raise RuntimeError(f"local LLM {r.status_code}: {r.text[:200]}")
        try:
            action = json.loads(r.json()["choices"][0]["message"].get("content") or "{}").get("action")
        except (json.JSONDecodeError, KeyError, IndexError):
            return None
        return action if action in names else None

    async def stream(self, instructions: str, messages: list[dict],
                     tools: list[dict] | None = None) -> AsyncIterator[tuple]:
        t0, first = time.perf_counter(), None
        if tools:
            action = await self._action(messages, tools)
            if action:
                log.info("local LLM action %s in %.2fs", action, time.perf_counter() - t0)
                yield ("tool", action, {})
                return
        body = self._body(instructions, messages, None, stream=True)      # a plain spoken answer
        calls: dict[int, dict] = {}
        thinking = False
        async with self.local.http.stream("POST", self.local.url + "/llm/v1/chat/completions", json=body,
                                          timeout=httpx.Timeout(60, connect=5)) as r:
            if r.status_code != 200:
                detail = (await r.aread())[:200]
                raise RuntimeError(f"local LLM {r.status_code}: {detail!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    d = json.loads(data)
                except json.JSONDecodeError:
                    continue
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    text = delta.get("content") or ""
                    if text:
                        # belt and braces: never speak a thinking block if the template emits one
                        if "<think>" in text:
                            thinking, text = True, text.split("<think>")[0]
                        if thinking and "</think>" in (delta.get("content") or ""):
                            thinking, text = False, (delta.get("content") or "").split("</think>", 1)[1]
                        elif thinking:
                            text = ""
                    if text:
                        if first is None:
                            first = time.perf_counter() - t0
                        yield ("text", text)
                    for tc in delta.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), {"name": "", "args": ""})
                        fn = tc.get("function") or {}
                        c["name"] += fn.get("name") or ""
                        c["args"] += fn.get("arguments") or ""
        for _, c in sorted(calls.items()):
            try:
                args = json.loads(c["args"] or "{}")
            except json.JSONDecodeError:
                args = {}
            if c["name"]:
                yield ("tool", c["name"], args)
        log.info("local LLM stream: first text %.2fs, total %.2fs", first or -1, time.perf_counter() - t0)

    async def complete_json(self, instructions: str, prompt: str, schema: dict, name: str = "result") -> dict:
        body = self._body(instructions, [{"role": "user", "content": prompt}], None,
                          response_format={"type": "json_schema",
                                           "json_schema": {"name": name, "schema": schema, "strict": True}})
        r = await self.local.http.post(self.local.url + "/llm/v1/chat/completions", json=body, timeout=40.0)
        if r.status_code != 200:
            raise RuntimeError(f"local LLM {r.status_code}: {r.text[:200]}")
        text = r.json()["choices"][0]["message"].get("content") or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        return json.loads(text)


# ------------------------------------------------------------------------------ speech-to-text
class LocalSTT:
    """Parakeet through the gateway's /speech/ws/listen (server-side VAD, partial transcripts).
    Same interface as eleven.ElevenSTT: feed(pcm) and the two callbacks."""
    provider = "local"

    def __init__(self, local: LocalModels, on_partial: Callback, on_final: Callback, idle_close: float = 60.0):
        self.local = local
        self.on_partial, self.on_final = on_partial, on_final
        self.idle_close = idle_close
        self.ws = None
        self.task: asyncio.Task | None = None
        self.buffer: deque[bytes] = deque(maxlen=30)
        self.last_audio = 0.0
        self.closed = False
        self.fails = 0

    def url(self) -> str:
        return self.local.url.replace("http", "ws", 1) + "/speech/ws/listen"

    async def feed(self, pcm: bytes) -> None:
        self.last_audio = time.monotonic()
        if self.closed:
            return
        if self.ws is None:
            self.buffer.append(pcm)
            if self.task is None or self.task.done():
                self.task = asyncio.create_task(self._run())
            return
        try:
            await self.ws.send(pcm)
        except Exception:
            self.ws = None

    async def _idle(self):
        while self.ws is not None:
            await asyncio.sleep(1.0)
            if time.monotonic() - self.last_audio > self.idle_close:
                ws, self.ws = self.ws, None
                if ws is not None:
                    await ws.close()
                return

    async def _run(self):
        backoff = 1.0
        while not self.closed and time.monotonic() - self.last_audio < self.idle_close:
            try:
                async with websockets.connect(self.url(), additional_headers={"Authorization": f"Bearer {self.local.key}"},
                                              max_size=None, ping_interval=20, open_timeout=8) as ws:
                    self.ws = ws
                    backoff, self.fails = 1.0, 0
                    log.info("local STT stream open")
                    while self.buffer:
                        await ws.send(self.buffer.popleft())
                    idle = asyncio.create_task(self._idle())
                    try:
                        async for raw in ws:
                            if isinstance(raw, bytes):
                                continue
                            d = json.loads(raw)
                            try:
                                if d.get("type") == "partial" and d.get("text", "").strip():
                                    await self.on_partial(d["text"])
                                elif d.get("type") == "transcript" and d.get("text", "").strip():
                                    await self.on_final(d["text"])
                            except Exception:
                                log.exception("STT callback failed")
                    finally:
                        idle.cancel()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.fails += 1
                log.warning("local STT stream dropped: %s", type(e).__name__)
                if self.fails >= 2:
                    self.local.mark_down("stt", "unreachable")     # the hub moves this session to the cloud
                    break
            finally:
                self.ws = None
            if self.closed:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 10.0)

    async def close(self):
        self.closed = True
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass
        if self.task:
            self.task.cancel()


# ------------------------------------------------------------------------------ routing
class RoutedTTS:
    """What a coach holds as `tts`: the session's chosen provider, the other one as fallback."""

    def __init__(self, pick: Callable[[], list[tuple[str, object]]]):
        self._pick = pick           # -> [(kind, provider), ...] in order of preference, available ones only

    @property
    def audio_format(self) -> str:
        order = self._pick()
        return getattr(order[0][1], "audio_format", "mp3") if order else "mp3"

    def prefetch(self, text: str) -> None:
        order = self._pick()
        if order and hasattr(order[0][1], "prefetch"):
            order[0][1].prefetch(text)

    async def synth(self, text: str, sid: str | None = None) -> bytes | None:
        for _, p in self._pick():
            audio = await p.synth(text, sid)
            if audio:
                self._last = p
                return audio
        return None

    def duration(self, audio: bytes | None, text: str) -> float:
        p = getattr(self, "_last", None)
        if p is not None and hasattr(p, "duration"):
            return p.duration(audio, text)
        return estimate_seconds(text)


class RoutedLLM:
    """What a coach holds as `llm`."""

    def __init__(self, pick: Callable[[], list[tuple[str, object]]], on_fail: Callable[[str, str], None]):
        self._pick, self._on_fail = pick, on_fail

    @property
    def model(self) -> str:
        order = self._pick()
        return getattr(order[0][1], "model", "") if order else ""

    async def warm(self) -> None:
        order = self._pick()
        if order and hasattr(order[0][1], "warm"):
            await order[0][1].warm()

    async def stream(self, instructions: str, messages: list[dict], tools: list[dict] | None = None):
        order = self._pick()
        if not order:
            raise RuntimeError("no language model available")
        for n, (kind, p) in enumerate(order):
            started = False
            try:
                async for item in p.stream(instructions, messages, tools):
                    started = True
                    yield item
                return
            except Exception as e:
                self._on_fail(kind, type(e).__name__)
                if started or n == len(order) - 1:      # half an answer is out: don't start another
                    raise
                log.warning("%s LLM failed (%s); trying the other one", kind, type(e).__name__)

    async def complete_json(self, instructions: str, prompt: str, schema: dict, name: str = "result") -> dict:
        order = self._pick()
        if not order:
            raise RuntimeError("no language model available")
        for n, (kind, p) in enumerate(order):
            try:
                return await p.complete_json(instructions, prompt, schema, name)
            except Exception as e:
                self._on_fail(kind, type(e).__name__)
                if n == len(order) - 1:
                    raise
        raise RuntimeError("unreachable")
