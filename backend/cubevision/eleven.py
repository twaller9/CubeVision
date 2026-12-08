"""ElevenLabs text-to-speech and realtime speech-to-text.

    ELEVENLABS_API_KEY           required (from the environment or .env)
    CUBEVISION_VOICE_ID          default Jessica (premade, warm and bright, conversational)
    CUBEVISION_TTS_MODEL         default eleven_flash_v2_5 (low latency)
    CUBEVISION_TTS_FORMAT        default mp3_44100_128
    CUBEVISION_STT_MODEL         default scribe_v3_live (falls back to scribe_v2_realtime)
    CUBEVISION_STT_VAD_SECS      silence that ends an utterance, default 0.5
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections import OrderedDict, deque
from typing import Awaitable, Callable

import httpx
import websockets

from .config import env

log = logging.getLogger("cubevision.voice")

API = "https://api.elevenlabs.io"
DEFAULT_VOICE = "cgSgspJ2msm6clMCkdW9"      # "Jessica - Playful, Bright, Warm" (premade)
DEFAULT_TTS_MODEL = "eleven_flash_v2_5"
DEFAULT_STT_MODEL = "scribe_v3_live"
FALLBACK_STT_MODEL = "scribe_v2_realtime"
KEYTERMS = ["cube", "Rubik's cube", "white cross", "yellow cross", "corner", "edge", "next", "repeat",
            "go back", "clockwise", "counter-clockwise"]


def estimate_seconds(text: str) -> float:
    """Rough speaking time of `text` (used when there is no audio to measure)."""
    return 0.4 + len(text.split()) / 2.7


class ElevenTTS:
    def __init__(self, api_key: str, voice_id: str | None = None, model_id: str | None = None,
                 output_format: str | None = None, cache_size: int = 300):
        self.voice_id = voice_id or env("CUBEVISION_VOICE_ID") or DEFAULT_VOICE
        self.model_id = model_id or env("CUBEVISION_TTS_MODEL") or DEFAULT_TTS_MODEL
        self.output_format = output_format or env("CUBEVISION_TTS_FORMAT") or "mp3_44100_128"
        self.audio_format = self.output_format.split("_")[0]
        try:
            self.bitrate = int(self.output_format.split("_")[2]) * 1000 if self.audio_format == "mp3" else 0
        except (IndexError, ValueError):
            self.bitrate = 128000
        self.http = httpx.AsyncClient(base_url=API, headers={"xi-api-key": api_key},
                                      timeout=httpx.Timeout(20, connect=5))
        self.cache: OrderedDict[str, bytes] = OrderedDict()
        self.cache_size = cache_size
        self.inflight: dict[str, asyncio.Future] = {}

    def duration(self, audio: bytes | None, text: str) -> float:
        if audio and self.bitrate:
            return len(audio) * 8 / self.bitrate
        return estimate_seconds(text)

    def prefetch(self, text: str) -> None:
        """Start synthesising `text` now so a later synth() of the same text is instant."""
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
            r = await self.http.post(f"/v1/text-to-speech/{self.voice_id}/stream",
                                     params={"output_format": self.output_format},
                                     json={"text": text, "model_id": self.model_id,
                                           "voice_settings": {"stability": 0.5, "similarity_boost": 0.75,
                                                              "style": 0.0, "speed": 1.0}})
            if r.status_code != 200:
                log.warning("TTS failed (%s): %s", r.status_code, r.text[:200])
                return None
            audio = r.content
            self.cache[text] = audio
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            log.info("TTS %.2fs for %d chars", time.perf_counter() - t0, len(text))
            return audio
        except Exception as e:
            log.warning("TTS error: %s", e)
            return None
        finally:
            self.inflight.pop(text, None)

    async def pcm16k(self, text: str) -> bytes:
        """Raw PCM16 mono 16 kHz (for the smoke test)."""
        r = await self.http.post(f"/v1/text-to-speech/{self.voice_id}/stream", params={"output_format": "pcm_16000"},
                                 json={"text": text, "model_id": self.model_id})
        r.raise_for_status()
        return r.content


Callback = Callable[[str], Awaitable[None]]


class ElevenSTT:
    """One realtime transcription stream for one session.

    Opened on the first audio chunk, kept alive with silence while the mic is quiet, closed
    after `idle_close` seconds without any audio, reopened (with backoff) when it drops.
    Audio that arrives while connecting is buffered (up to 3 s) and sent once connected.
    """

    KEEPALIVE_S = 5.0
    SILENCE = b"\0" * 3200    # 100 ms

    def __init__(self, api_key: str, on_partial: Callback, on_final: Callback,
                 model: str | None = None, vad_secs: float | None = None, idle_close: float = 60.0):
        self.key = api_key
        self.on_partial, self.on_final = on_partial, on_final
        self.model = model or env("CUBEVISION_STT_MODEL") or DEFAULT_STT_MODEL
        self.vad_secs = vad_secs or float(env("CUBEVISION_STT_VAD_SECS") or 0.5)
        self.idle_close = idle_close
        self.ws = None
        self.task: asyncio.Task | None = None
        self.buffer: deque[bytes] = deque(maxlen=30)
        self.last_audio = 0.0
        self.last_send = 0.0
        self.blocked_until = 0.0
        self.closed = False

    def url(self) -> str:
        q = [("model_id", self.model), ("audio_format", "pcm_16000"), ("commit_strategy", "vad"),
             ("vad_silence_threshold_secs", str(self.vad_secs)), ("language_code", "en")]
        q += [("keyterms", k) for k in KEYTERMS]
        return "wss://api.elevenlabs.io/v1/speech-to-text/realtime?" + str(httpx.QueryParams(q))

    async def feed(self, pcm: bytes) -> None:
        now = time.monotonic()
        self.last_audio = now
        if self.closed or now < self.blocked_until:
            return
        if self.ws is None:
            self.buffer.append(pcm)
            if self.task is None or self.task.done():
                self.task = asyncio.create_task(self._run())
            return
        await self._send(pcm)

    async def _send(self, pcm: bytes) -> None:
        msg = {"message_type": "input_audio_chunk", "audio_base_64": base64.b64encode(pcm).decode(),
               "commit": False, "sample_rate": 16000}
        try:
            await self.ws.send(json.dumps(msg))
            self.last_send = time.monotonic()
        except Exception:
            self.ws = None

    async def _keepalive(self):
        while self.ws is not None:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            if now - self.last_audio > self.idle_close:
                log.info("STT idle, closing stream")
                ws, self.ws = self.ws, None
                if ws is not None:
                    await ws.close()
                return
            if self.ws is not None and now - self.last_send > self.KEEPALIVE_S:
                await self._send(self.SILENCE * 3)

    async def _run(self):
        backoff = 1.0
        while not self.closed and time.monotonic() - self.last_audio < self.idle_close:
            try:
                async with websockets.connect(self.url(), additional_headers={"xi-api-key": self.key},
                                              max_size=None, ping_interval=20, open_timeout=10) as ws:
                    self.ws = ws
                    backoff = 1.0
                    while self.buffer:
                        await self._send(self.buffer.popleft())
                    ka = asyncio.create_task(self._keepalive())
                    try:
                        async for raw in ws:
                            await self._on_message(json.loads(raw))
                    finally:
                        ka.cancel()
            except websockets.InvalidStatus as e:
                code = e.response.status_code
                if self.model != FALLBACK_STT_MODEL and code in (400, 404, 422):
                    log.warning("STT model %s rejected (%s); falling back to %s", self.model, code, FALLBACK_STT_MODEL)
                    self.model = FALLBACK_STT_MODEL
                    continue
                log.warning("STT connect failed: HTTP %s", code)
                if code in (401, 403):
                    self.blocked_until = time.monotonic() + 60
                    break
            except (OSError, websockets.WebSocketException, asyncio.TimeoutError) as e:
                log.warning("STT stream dropped: %s", e)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("STT stream crashed")
            finally:
                self.ws = None
            if self.closed or time.monotonic() < self.blocked_until:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30.0)

    async def _on_message(self, d: dict):
        t = d.get("message_type", "")
        try:
            if t == "partial_transcript":
                if d.get("text", "").strip():
                    await self.on_partial(d["text"])
            elif t.startswith("committed_transcript"):
                if t == "committed_transcript" and d.get("text", "").strip():
                    await self.on_final(d["text"])
            elif t == "session_started":
                log.info("STT session started (%s)", self.model)
            elif "error" in t or t in ("quota_exceeded", "rate_limited", "resource_exhausted",
                                       "session_time_limit_exceeded", "commit_throttled"):
                log.warning("STT %s: %s", t, str(d.get("error") or d.get("message") or "")[:200])
                if t in ("auth_error", "quota_exceeded"):
                    self.blocked_until = time.monotonic() + 60
                    if self.ws is not None:
                        await self.ws.close()
        except Exception:
            log.exception("STT callback failed")

    async def close(self):
        self.closed = True
        if self.ws is not None:
            await self.ws.close()
        if self.task:
            self.task.cancel()
