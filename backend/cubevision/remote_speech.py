"""Speech plug-in that talks to the separate speech service (speech/cubespeech).

    CUBEVISION_SPEECH=cubevision.remote_speech:RemoteSpeech
    CUBEVISION_SPEECH_URL=http://127.0.0.1:8001        (default)

- speak():    POST /tts  -> WAV, which the hub attaches to any event with "say".
- on_audio(): mic PCM16 from the glasses or the web app is streamed to /ws/listen,
              where Silero VAD cuts it into utterances and Parakeet transcribes them.
- Each transcript is pushed to every client as a `transcript` event, then
  `respond()` asks the LLM agent (agent.py) what to say back.

Events this plug-in emits (to phone and viewers):
    {"type": "listening", "state": "speech" | "processing"}
    {"type": "transcript", "role": "user", "text": "..."}
    {"type": "reply", "role": "agent", "say": "..."}      (+ audio_b64 from speak())
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Awaitable, Callable

import httpx
import websockets

from .agent import Agent

log = logging.getLogger("cubevision.speech")

Emit = Callable[[str, list[dict]], Awaitable[None]]


class _Stream:
    """One /ws/listen connection per session, opened lazily on the first audio chunk."""

    RETRY_S = 3.0

    def __init__(self, owner: "RemoteSpeech", sid: str):
        self.owner, self.sid = owner, sid
        self.ws = None
        self.task: asyncio.Task | None = None
        self.last_attempt = 0.0

    async def send(self, pcm16: bytes):
        if self.ws is None:
            if (self.task is None or self.task.done()) and time.monotonic() - self.last_attempt > self.RETRY_S:
                self.last_attempt = time.monotonic()
                self.task = asyncio.create_task(self._run())
            return  # drop audio until connected; VAD pre-roll covers the gap
        try:
            await self.ws.send(pcm16)
        except websockets.ConnectionClosed:
            self.ws = None

    async def control(self, msg: dict):
        if self.ws is not None:
            try:
                await self.ws.send(json.dumps(msg))
            except websockets.ConnectionClosed:
                self.ws = None

    async def _run(self):
        url = self.owner.ws_url + "/ws/listen"
        try:
            async with websockets.connect(url, max_size=None, ping_interval=20) as ws:
                self.ws = ws
                log.info("speech stream open for session %s", self.sid)
                async for raw in ws:
                    await self.owner._on_service_event(self.sid, json.loads(raw))
        except (OSError, websockets.WebSocketException) as e:
            log.warning("speech service %s unavailable: %s", url, e)
        except Exception:
            log.exception("speech stream for %s crashed", self.sid)
        finally:
            self.ws = None

    async def close(self):
        if self.ws is not None:
            await self.ws.close()
        if self.task:
            self.task.cancel()


class RemoteSpeech:
    audio_format = "wav"

    def __init__(self):
        base = os.environ.get("CUBEVISION_SPEECH_URL", "http://127.0.0.1:8001").rstrip("/")
        self.ws_url = "ws" + base[len("http"):] if base.startswith("http") else base
        self.http = httpx.AsyncClient(base_url=base, timeout=30)
        self.voice = os.environ.get("CUBEVISION_VOICE")  # optional Kokoro voice override
        self.emit: Emit | None = None
        self.streams: dict[str, _Stream] = {}
        self.snapshots: dict[str, dict] = {}
        self.agent = Agent()
        log.info("RemoteSpeech using %s", base)

    # ---- plug-in interface -------------------------------------------------
    def attach(self, emit: Emit) -> None:
        self.emit = emit

    async def speak(self, session_id: str, text: str) -> bytes | None:
        body = {"text": text}
        if self.voice:
            body["voice"] = self.voice
        r = await self.http.post("/tts", json=body)
        r.raise_for_status()
        return r.content

    async def on_audio(self, session_id: str, pcm16: bytes) -> list[dict]:
        st = self.streams.get(session_id)
        if st is None:
            st = self.streams[session_id] = _Stream(self, session_id)
        await st.send(pcm16)
        return []

    async def control(self, session_id: str, msg: dict) -> None:
        """Forward {"type": "pause" | "resume" | "reset"} to the VAD stream."""
        if st := self.streams.get(session_id):
            await st.control(msg)

    def context(self, session_id: str, snapshot: dict) -> None:
        self.snapshots[session_id] = snapshot

    # ---- conversation ------------------------------------------------------
    async def respond(self, session_id: str, text: str) -> str | None:
        """What the agent says back to a user utterance."""
        return await self.agent.reply(session_id, text, self.snapshots.get(session_id))

    async def _on_service_event(self, sid: str, ev: dict):
        if self.emit is None:
            return
        t = ev.get("type")
        if t == "speech_start":
            await self.emit(sid, [{"type": "listening", "state": "speech"}])
        elif t == "speech_end":
            await self.emit(sid, [{"type": "listening", "state": "processing"}])
        elif t == "transcript":
            text = ev.get("text", "").strip()
            if not text:
                return
            # send the transcript first so it shows before TTS has finished
            await self.emit(sid, [{"type": "transcript", "role": "user", "text": text,
                                   "latency_s": ev.get("latency_s")}])
            reply = await self.respond(sid, text)
            if reply:
                await self.emit(sid, [{"type": "reply", "role": "agent", "say": reply}])
