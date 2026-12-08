"""CubeVision backend: receives frames and mic audio from the phone relay (glasses) and the
web app, runs vision + cube logic + the voice coach, and sends events back.

Run:  uvicorn cubevision.server:app --host 0.0.0.0 --port 8000

The wire protocol (v2) is documented in ../PROTOCOL.md:
  WS /ws/device?session=default   phone relay: binary 0x01+JPEG / 0x02+PCM16, JSON commands;
                                  receives each event as its own JSON message
  WS /ws/viewer?session=default   web app: receives {"events": [...], "snapshot": {...}}

Services (keys from the environment or a .env file found upward from backend/):
  ELEVENLABS_API_KEY   speech-to-text (realtime Scribe) and text-to-speech
  OPENAI_API_KEY       answers to questions (gpt-6-luna)
  CUBEVISION_VISION    vision plug-in (default: built-in model if backend/models has weights; "none" = off)
  CUBEVISION_SPEECH    legacy speech plug-in (used for TTS / mic audio when ElevenLabs isn't configured)
Without keys the server still runs: a text-only coach.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import random
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from .assemble import FaceObservation, observation_of
from .coach import Coach
from .config import allow_large_ws_headers, env, load_env
from .conversation import store as conversation
from . import vision_view
from .cube import FACES, FACE_TURNS, SOLVED, apply, centers
from .diag import ScanRecorder
from .eleven import ElevenSTT, ElevenTTS, estimate_seconds
from .llm import OpenAILLM
from .pieces import validate
from .plugins import NullSpeech, NullVision, load_speech, load_vision
from .providers import LOCAL_NAMES, LocalModels, LocalSTT, RoutedLLM, RoutedTTS
from .solver.cfop import DEFAULT_SCHEME, solve
from .tracker import Session

log = logging.getLogger("cubevision")
logging.basicConfig(level=logging.INFO)

load_env()
allow_large_ws_headers()
vision = load_vision()
recorder = ScanRecorder()       # scan diagnostics (cubevision/diag.py), data/diagnostics/
recorder.info = {"vision": type(vision).__name__}


def _set_torch_threads():
    """Vision runs one frame at a time on its own thread. On this 4P+8E-core CPU, 6 intra-op
    threads were as fast as 12 alone and much steadier under load (12 waits on busy E-cores and
    starves the event loop / speech). CUBEVISION_TORCH_THREADS overrides; 0 = torch default."""
    import sys
    torch = sys.modules.get("torch")
    n = int(env("CUBEVISION_TORCH_THREADS") or 6)
    if torch is not None and n > 0:
        torch.set_num_threads(n)


_set_torch_threads()
speech = load_speech()          # legacy plug-in (NullSpeech unless CUBEVISION_SPEECH is set)
LEGACY_SPEECH = bool(env("CUBEVISION_SPEECH"))

FRAME, AUDIO = 0x01, 0x02
# level "full" = one step for the top face and one to finish (full OLL + PLL); "2look" = two shorter
# steps each. stt / tts / llm: which model does speech-to-text, the voice and the answers: "local"
# (our own GPU machine, providers.py) or "cloud"; the other one is used when the chosen one is down.
DEFAULT_SETTINGS = {"voice_output": "web", "mic_source": "glasses", "level": "full", "mic": "on",
                    "stt": "local", "tts": "local", "llm": "local"}
SETTING_VALUES = {"voice_output": ("web", "glasses"), "mic_source": ("glasses", "web"), "level": ("2look", "full"),
                  "mic": ("on", "off"), "stt": ("local", "cloud"), "tts": ("local", "cloud"),
                  "llm": ("local", "cloud")}
CLOUD_NAMES = {"stt": "ElevenLabs Scribe", "tts": "ElevenLabs Flash v2.5", "llm": "gpt-6-luna"}      # mic off = one-way coach: nothing the user says is listened to


class PluginTTS:
    """TTS through a legacy CUBEVISION_SPEECH plug-in's speak()."""

    def __init__(self, sp):
        self.sp = sp
        self.audio_format = getattr(sp, "audio_format", "mp3")

    async def synth(self, text: str, sid: str | None = None) -> bytes | None:
        try:
            return await self.sp.speak(sid or "default", text)
        except Exception:
            log.exception("speech.speak failed")
            return None

    def duration(self, audio, text):
        return estimate_seconds(text)


class Hub:
    def __init__(self, tts=None, llm=None, stt_key: str = "", clock=None, vision_enabled: bool = False,
                 local: LocalModels | None = None, require_start: bool = False):
        # require_start: a session does nothing until Start is pressed (the real server). Idle =
        # camera frames and mic audio are dropped, the coach is silent, the phone releases the glasses.
        self.require_start = require_start
        # tts / llm / stt_key are the cloud providers; `local` the ones on our own machine
        self.tts, self.llm, self.stt_key, self.clock = tts, llm, stt_key, clock
        self.local = local
        self.vision_enabled = vision_enabled
        self.coaches: dict[str, Coach] = {}
        self.devices: dict[str, set[WebSocket]] = {}
        self.viewers: dict[str, set[WebSocket]] = {}
        self.settings: dict[str, dict] = {}
        self.busy: dict[str, bool] = {}
        self.last_frame: dict[str, float] = {}
        self.mic_on: dict[str, bool] = {}
        self.last_device_audio: dict[str, float] = {}
        self.stt: dict[str, ElevenSTT] = {}
        self.locks: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}
        self.vision_last: dict[str, dict] = {}   # vision_view.frame_summary of the last analysed frame
        self.last_clients: dict[str, dict] = {}
        self.audio_viewer: dict[str, WebSocket] = {}
        self.stats: dict[str, FrameStats] = {}
        self.pipes: dict[str, FramePipe] = {}
        self.started: dict[str, bool] = {}     # Start pressed on the phone or the web app (shared)
        self._slow_since: dict[str, float] = {}
        self._slow_said: dict[str, float] = {}

    def frame_stats(self, sid: str) -> "FrameStats":
        st = self.stats.get(sid)
        if st is None:
            st = self.stats[sid] = FrameStats()
        return st

    # ------------------------------------------------------------ state
    def coach(self, sid: str) -> Coach:
        if sid not in self.coaches:
            st = self.get_settings(sid)
            sess = Session(scheme=dict(DEFAULT_SCHEME), level=st["level"])
            tts, llm = self.tts, self.llm
            if self.local is not None:      # the coach asks per call which provider this session uses
                tts = RoutedTTS(lambda sid=sid: self.providers(sid, "tts"))
                llm = RoutedLLM(lambda sid=sid: self.providers(sid, "llm"), self._provider_failed)
            self.coaches[sid] = Coach(sid, sess, lambda evs, sid=sid: self.emit(sid, evs), tts=tts,
                                      llm=llm, clock=self.clock, vision_enabled=self.vision_enabled)
            self.coaches[sid].active = not self.idle(sid)
            if hasattr(self.coaches[sid], "on_reset"):     # SM-19: coach-side hook, if present
                self.coaches[sid].on_reset = lambda sid=sid: self._on_reset(sid)
        return self.coaches[sid]

    def _on_reset(self, sid: str) -> None:
        """"Start over" (from the web app, the phone or by voice): fresh vision state, and the
        session is not started any more, so the web app goes back to its Start screen."""
        _reset_vision()
        _stop_demo(sid)
        try:
            asyncio.get_running_loop().create_task(self.set_started(sid, False))
        except RuntimeError:
            self.started[sid] = False

    def idle(self, sid: str) -> bool:
        """Not started yet (or stopped): nothing is watched, heard or said."""
        return self.require_start and not self.started.get(sid)

    def session(self, sid: str) -> Session:
        return self.coach(sid).session

    def get_settings(self, sid: str) -> dict:
        return self.settings.setdefault(sid, dict(DEFAULT_SETTINGS))

    def voice_flags(self) -> dict:
        loc = self.local
        return {"stt": bool(self.stt_key) or (LEGACY_SPEECH and hasattr(speech, "on_audio")) or bool(loc and loc.ok("stt")),
                "tts": self.tts is not None or bool(loc and loc.ok("tts")),
                "llm": self.llm is not None or bool(loc and loc.ok("llm"))}

    # ------------------------------------------------------------ local / cloud models
    def _cloud(self, kind: str):
        return {"stt": self.stt_key or None, "tts": self.tts, "llm": self.llm}[kind]

    def _local(self, kind: str):
        loc = self.local
        if loc is None or not loc.ok(kind):
            return None
        return {"stt": loc, "tts": loc.tts, "llm": loc.llm}[kind]

    def providers(self, sid: str, kind: str) -> list[tuple[str, object]]:
        """The available providers for `kind`, the session's choice first."""
        want = self.get_settings(sid).get(kind, "local")
        both = {"local": self._local(kind), "cloud": self._cloud(kind)}
        order = [want, "cloud" if want == "local" else "local"]
        return [(k, both[k]) for k in order if both[k] is not None]

    def _provider_failed(self, kind: str, why: str) -> None:
        if kind == "local" and self.local is not None:
            self.local.mark_down("llm", why)

    def providers_view(self, sid: str) -> dict:
        """snapshot.voice.providers: what was chosen, what is in use, what is available."""
        out = {}
        loc = self.local
        for kind in ("stt", "tts", "llm"):
            order = self.providers(sid, kind)
            cloud_ok = self._cloud(kind) is not None
            out[kind] = {
                "want": self.get_settings(sid).get(kind, "local"), "using": order[0][0] if order else None,
                # configured = it is set up at all (an address / a key); ok = it works right now
                "local": {"ok": bool(loc and loc.ok(kind)), "configured": loc is not None,
                          "model": (loc.models if loc else LOCAL_NAMES)[kind],
                          "note": "" if (loc and loc.ok(kind)) else (loc.note[kind] if loc else "not set up")},
                "cloud": {"ok": cloud_ok, "configured": cloud_ok,
                          "model": getattr(self.llm, "model", CLOUD_NAMES["llm"]) if kind == "llm" and self.llm
                          else CLOUD_NAMES[kind], "note": "" if cloud_ok else "no API key"}}
        return out

    def clients(self, sid: str) -> dict:
        now = time.monotonic()
        return {"device": bool(self.devices.get(sid)),
                "camera": now - self.last_frame.get(sid, -1e9) < 2.0,
                "device_mic": self.get_settings(sid)["mic"] == "on" and (
                    bool(self.mic_on.get(sid)) or now - self.last_device_audio.get(sid, -1e9) < 2.0),
                "viewers": len(self.viewers.get(sid, ()))}

    def snapshot(self, sid: str) -> dict:
        c = self.coach(sid)
        snap = c.session.snapshot()
        snap["settings"] = dict(self.get_settings(sid))
        snap["clients"] = self.clients(sid)
        snap["voice"] = {"state": c.voice_state, **self.voice_flags(), "providers": self.providers_view(sid),
                         "local": self.local.view() if self.local is not None else {
                             "url": LocalModels.default_url(), "default": LocalModels.default_url(),
                             "configured": False, "ok": False, "note": "no key configured on the server"}}
        snap["caption"] = c.caption
        snap["started"] = bool(self.started.get(sid))
        snap["demo"] = sid in DEMOS          # the full demo runs (or ran) on a virtual cube
        link = self.link_view(sid)
        if link is not None:
            snap["clients"]["link"] = link
        if sid in self.stats:
            snap["frames"] = self.stats[sid].to_dict()
        # "Live vision" panel: the last analysed frame, and while scanning how sure each sticker is
        snap["vision"] = {"last": self.vision_last.get(sid),
                          "certainty": vision_view.scan_certainty(c.session.scan) if c.session.phase == "scanning" else None}
        return snap

    # ------------------------------------------------------------ output
    async def emit(self, sid: str, events: list[dict]):
        """Send events to every client of the session. Viewers also get the snapshot (an empty
        `events` list just refreshes it). `audio_b64` only goes to the `voice_output` side."""
        conversation.record_events(sid, events)
        if events:
            recorder.event(sid, events)
            recorder.mic_events(sid, events)
        snap = self.snapshot(sid)
        self.last_clients[sid] = snap["clients"]
        try:
            speech.context(sid, snap)
        except Exception:
            pass
        out = self.get_settings(sid)["voice_output"]
        strip = [{k: v for k, v in e.items() if k != "audio_b64"} for e in events]
        dev_events = events if out == "glasses" else strip
        view_events = events if out == "web" else strip
        msg = {"events": view_events, "snapshot": snap}
        audio_ws = self.audio_viewer.get(sid)
        if audio_ws is not None and audio_ws in self.viewers.get(sid, ()) and view_events is events:
            msg_noaudio = {"events": strip, "snapshot": snap}
        else:
            msg_noaudio = msg
        lock = self._lock(sid)
        async with lock:
            # Concurrent, each bounded: a half-open socket (phone dropped off Wi-Fi) is closed
            # and dropped after SEND_TIMEOUT instead of freezing viewers, speech and frames (SM-12).
            jobs = [self._send_all(ws, dev_events, self.devices.get(sid))
                    for ws in list(self.devices.get(sid, ())) if dev_events]
            jobs += [self._send_all(ws, [msg if (msg_noaudio is msg or ws is audio_ws) else msg_noaudio],
                                    self.viewers.get(sid))
                     for ws in list(self.viewers.get(sid, ()))]
            if jobs:
                await asyncio.gather(*jobs)

    def _lock(self, sid: str) -> asyncio.Lock:
        """Per-session send lock. An asyncio.Lock belongs to one event loop, so make a fresh
        one if the loop changed (each test client runs its own loop; reusing the old lock
        there raised "bound to a different event loop" or waited forever)."""
        loop = asyncio.get_running_loop()
        held = self.locks.get(sid)
        if held is None or held[0] is not loop:
            held = self.locks[sid] = (loop, asyncio.Lock())
        return held[1]

    SEND_TIMEOUT = 2.0

    async def _send_all(self, ws, msgs: list[dict], group: set | None):
        try:
            for m in msgs:
                await asyncio.wait_for(ws.send_json(m), self.SEND_TIMEOUT)
        except Exception:
            if group is not None:
                group.discard(ws)
            try:
                await asyncio.wait_for(ws.close(), 0.5)
            except Exception:
                pass

    def audio_viewer_ok(self, sid: str, ws) -> bool:
        """Viewer audio (0x02 mic, speech acks) is taken only from the session's audio viewer
        (newest tab that connected with ?audio=1); with none, from any viewer (SM-13)."""
        a = self.audio_viewer.get(sid)
        return a is None or a not in self.viewers.get(sid, ()) or a is ws

    async def update_viewers(self, sid: str, events: list[dict] | None = None):
        await self.emit(sid, events or [])

    # ------------------------------------------------------------ input
    async def audio(self, sid: str, pcm: bytes, side: str):
        """Mic audio from `side` ("glasses" = device, "web" = viewer). Only the side selected by
        the mic_source setting is listened to."""
        if side == "glasses":
            self.last_device_audio[sid] = time.monotonic()
        st = self.get_settings(sid)
        if st["mic"] == "off" or st["mic_source"] != side or self.idle(sid):
            return
        order = self.providers(sid, "stt")
        if order:
            kind = order[0][0]
            stt = self.stt.get(sid)
            if stt is not None and getattr(stt, "provider", kind) != kind:
                # the setting changed, or the provider in use went away: move the stream over
                self.stt.pop(sid, None)
                try:
                    await stt.close()
                except Exception:
                    pass
                stt = None
            if stt is None:
                c = self.coach(sid)

                async def on_partial(text, c=c, kind=kind):      # raw transcripts go on the mic timeline
                    recorder.mic_note(sid, "partial", text=text, provider=kind)
                    await c.on_partial(text)

                async def on_final(text, c=c, kind=kind):
                    recorder.mic_note(sid, "final", text=text, provider=kind)
                    await c.on_final(text)
                if kind == "local":
                    stt = LocalSTT(self.local, on_partial, on_final)
                else:
                    stt = ElevenSTT(self.stt_key, on_partial, on_final)
                    stt.provider = "cloud"
                self.stt[sid] = stt
            recorder.mic(sid, pcm, side, getattr(stt, "provider", kind))
            await stt.feed(pcm)
        elif LEGACY_SPEECH:
            await self.legacy_events(sid, await speech.on_audio(sid, pcm) or [])

    async def legacy_events(self, sid: str, events: list[dict]):
        """Events pushed by a legacy speech plug-in: replies with `say` are spoken by the coach."""
        c = self.coach(sid)
        rest = []
        for ev in events or []:
            if ev.get("say") and ev.get("type") in ("reply", "answer"):
                from .coach import Line
                c.enqueue(Line(ev["say"], kind="answer"))
            elif ev.get("type") == "transcript":
                rest.append({**ev, "final": True})
            else:
                rest.append(ev)
        if rest:
            await self.emit(sid, rest)

    async def set_settings(self, sid: str, changes: dict) -> dict:
        st = self.get_settings(sid)
        changed = {k: v for k, v in changes.items() if k in SETTING_VALUES and v in SETTING_VALUES[k] and st[k] != v}
        if not changed:
            return st
        st.update(changed)
        await self.emit(sid, [{"type": "settings", "settings": dict(st)}])
        if changed.get("mic") == "off":
            await self._mute(sid)
            recorder.mic_close(sid, "muted")
        if "level" in changed:
            c = self.coach(sid)
            c.session.level = st["level"]
            await c.handle(c.session.replan("level"))
        return st

    async def _mute(self, sid: str):
        """Mic switched off: drop the speech-to-text stream and anything half-heard."""
        stt = self.stt.pop(sid, None)
        if stt is not None and hasattr(stt, "close"):
            try:
                await stt.close()
            except Exception:
                log.exception("closing speech-to-text failed")
        c = self.coach(sid)
        if getattr(c, "hearing_since", None) is not None:
            c.hearing_since = None
            await c._voice()

    async def set_local_url(self, sid: str, url: str) -> list[dict]:
        if self.local is None:
            ev = [{"type": "warning", "message": "Local models are not set up on this server (no key)."}]
        elif not await self.local.set_url(url):
            ev = [{"type": "warning", "message": "That address is not a plain http(s) URL."}]
        else:
            for stt_sid, stt in list(self.stt.items()):      # streams to the old address: reopen on next audio
                if getattr(stt, "provider", "") == "local":
                    self.stt.pop(stt_sid, None)
                    try:
                        await stt.close()
                    except Exception:
                        pass
            for other in set(self.viewers) | {sid}:
                await self.emit(other, [])
            return []
        await self.emit(sid, ev)
        return ev

    async def set_started(self, sid: str, on: bool) -> bool:
        """Start / stop is shared: pressing Start on the phone starts the web app and the other
        way round. Idempotent, so clients may repeat it (no echo loops)."""
        if bool(self.started.get(sid)) == on:
            return False
        self.started[sid] = on
        c = self.coach(sid)
        if self.require_start:
            c.active = on
        if not on:
            _stop_demo(sid)
            if self.require_start:
                await c.stop("reset")            # stop talking, forget what was queued
                recorder.mic_close(sid, "stopped")
                stt = self.stt.pop(sid, None)
                if stt is not None and hasattr(stt, "close"):
                    try:
                        await stt.close()
                    except Exception:
                        pass
            await self.emit(sid, [{"type": "stop"}])
            return True
        await self.emit(sid, [{"type": "start"}])
        if self.require_start:                   # pick up where the session is
            if c.session.phase == "scanning":
                c.intro(force=True)
            else:
                c.resay_current()
        return True

    def link_view(self, sid: str) -> dict | None:
        """How the phone's video is arriving: {"recv_fps", "glasses_fps", "uplink_ms", "slow"}.
        slow = the glasses deliver frames but hardly any reach us, or they arrive seconds late:
        the phone's network path to this server is the problem, not the cube reading."""
        st = self.stats.get(sid)
        if st is None or not self.devices.get(sid) or self.idle(sid):
            return None
        now = time.monotonic()
        recv = st.rate("recv", now)
        glasses = (st.last_meta or {}).get("glasses_fps") or 0
        ups = [r["uplink"] for r in list(st.recent)[-5:] if r.get("uplink") is not None]
        uplink = sorted(ups)[len(ups) // 2] if ups else None
        fresh = now - self.last_frame.get(sid, -1e9) < 30
        slow = bool(fresh and ((glasses >= 8 and recv < 3) or (uplink is not None and uplink > 1500)))
        return {"recv_fps": recv, "glasses_fps": glasses, "uplink_ms": None if uplink is None else round(uplink),
                "slow": slow}

    async def _link_check(self, sid: str, c: Coach):
        """Say so when the phone's connection is too slow to work with (at most every 45 s)."""
        v = self.link_view(sid)
        now = time.monotonic()
        if not v or not v["slow"]:
            self._slow_since.pop(sid, None)
            return
        since = self._slow_since.setdefault(sid, now)
        if now - since >= 6 and now - self._slow_said.get(sid, -1e9) >= 45:
            self._slow_said[sid] = now
            log.warning("phone link slow for %s: %s", sid, v)
            from .coach import Line
            c.enqueue(Line("The phone's connection to the computer is very slow, so I can barely see. "
                           "Check the phone's Wi-Fi.", kind="nudge"))
            await self.emit(sid, [])

    async def ticker(self):
        while True:
            await asyncio.sleep(0.5)
            for sid, c in list(self.coaches.items()):
                try:
                    await self._link_check(sid, c)
                except Exception:
                    log.exception("link check failed for %s", sid)
                try:
                    await c.tick()
                    if self.clients(sid) != self.last_clients.get(sid):
                        await self.emit(sid, [])
                except Exception:
                    log.exception("tick failed for %s", sid)


def _make_hub() -> Hub:
    el, oa = env("ELEVENLABS_API_KEY"), env("OPENAI_API_KEY")
    tts = ElevenTTS(el) if el else (PluginTTS(speech) if LEGACY_SPEECH else None)
    llm = OpenAILLM(oa) if oa else None
    local = LocalModels.from_env()
    log.info("Cloud voice: STT %s, TTS %s, LLM %s", "elevenlabs" if el else ("plug-in" if LEGACY_SPEECH else "off"),
             "elevenlabs" if el else ("plug-in" if LEGACY_SPEECH else "off"), llm.model if llm else "off")
    log.info("Local models: %s", (local.url or "address from CUBEVISION_LOCAL_URL_CMD") if local else "not set up")
    return Hub(tts=tts, llm=llm, stt_key=el, vision_enabled=not isinstance(vision, NullVision), local=local,
               require_start=True)


hub = _make_hub()
if hasattr(speech, "attach"):
    speech.attach(hub.legacy_events)  # lets the legacy speech plug-in push transcripts/replies


@asynccontextmanager
async def lifespan(_app):
    tasks = [asyncio.create_task(hub.ticker()), asyncio.create_task(frame_stats_logger())]
    if hub.local is not None:
        async def providers_changed():          # a local model came up or went away: tell the viewers
            for sid in list(hub.viewers):
                await hub.emit(sid, [])
        tasks.append(asyncio.create_task(hub.local.watch(providers_changed)))
    log.info("Frame pipeline: %s; vision on a dedicated thread, torch threads %s", FRAME_PIPELINE, _torch_threads())
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()


app = FastAPI(title="CubeVision", lifespan=lifespan)

# ------------------------------------------------------------------ authentication
# CUBEVISION_AUTH_TOKEN set: every HTTP route and both WebSockets need it, as
# `Authorization: Bearer <token>` or `?token=<token>` (WebSockets and <img> URLs cannot set
# headers). Open without one: /health and /api/auth (lets a client find out whether it needs a
# token and whether the one it has is right). Not set: everything is open (development on a LAN).
class _RedactToken(logging.Filter):
    """Keep the access token out of the access log (it travels in WebSocket and image URLs)."""
    PAT = re.compile(r"(token=)[^&\s\"']+")

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.msg, str):
                record.msg = self.PAT.sub(r"\1<redacted>", record.msg)
            if record.args:
                record.args = tuple(self.PAT.sub(r"\1<redacted>", a) if isinstance(a, str) else a
                                    for a in record.args) if isinstance(record.args, tuple) else record.args
        except Exception:
            pass
        return True


for _name in ("uvicorn.access", "uvicorn.error", "uvicorn"):
    logging.getLogger(_name).addFilter(_RedactToken())

AUTH_TOKEN = env("CUBEVISION_AUTH_TOKEN")
AUTH_OPEN = ("/health", "/api/auth")
# CUBEVISION_WEB_DIR: a built web app (`nuxt generate` output, frontend/.output/public) served by
# this server at /, so one address carries the page, the API and the WebSockets. The page's own
# files hold no secrets and are public; everything under /api and /ws still needs the token.
WEB_DIR = Path(env("CUBEVISION_WEB_DIR")).resolve() if env("CUBEVISION_WEB_DIR") else None
NOT_WEB = ("/api", "/ws", "/docs", "/redoc", "/openapi.json", "/dashboard")


def web_file(path: str) -> Path | None:
    """The web app file for a URL path (index.html for the app's own routes), or None."""
    if WEB_DIR is None or path.startswith(NOT_WEB):
        return None
    f = (WEB_DIR / path.lstrip("/")).resolve()
    if WEB_DIR not in f.parents and f != WEB_DIR:
        return None                                   # no climbing out of the web directory
    if f.is_file():
        return f
    index = WEB_DIR / "index.html"
    return index if "." not in Path(path).name and index.is_file() else None
if not AUTH_TOKEN:
    log.warning("CUBEVISION_AUTH_TOKEN is not set: the API, camera frames and diagnostics are open to "
                "anyone who can reach this server")


def token_ok(headers, query) -> bool:
    if not AUTH_TOKEN:
        return True
    auth = headers.get("authorization", "")
    given = auth[7:].strip() if auth.lower().startswith("bearer ") else (query.get("token") or "")
    return bool(given) and hmac.compare_digest(given.encode(), AUTH_TOKEN.encode())


@app.middleware("http")
async def require_token(request: Request, call_next):
    if (AUTH_TOKEN and request.method != "OPTIONS" and request.url.path not in AUTH_OPEN
            and not (request.method in ("GET", "HEAD") and web_file(request.url.path) is not None)
            and not token_ok(request.headers, request.query_params)):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/api/auth")
async def get_auth(request: Request):
    return {"required": bool(AUTH_TOKEN), "ok": token_ok(request.headers, request.query_params)}

# The Nuxt web app (frontend/, port 3000) calls the REST API from another origin.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _parse_faces(faces: list[dict]) -> list[FaceObservation]:
    out = []
    for f in faces:
        try:
            out.append(FaceObservation.from_dict(f))
        except (ValueError, KeyError, TypeError) as e:
            log.warning("bad face observation %s: %s", f, e)
    return out


def _reset_vision():
    """Clear per-session vision state (e.g. colour calibration) if the plug-in keeps any."""
    if hasattr(vision, "reset"):
        vision.reset()


# ------------------------------------------------------------------ camera frames
# Frames from the phone go through one worker per session that always takes the *newest*
# frame waiting (a frame that is superseded before vision is free is dropped, never processed
# late). Vision runs on its own single thread so torch never blocks the event loop and never
# queues behind other to_thread work. FrameStats keeps rates and per-stage timings
# (GET /api/{session}/stats, snapshot["frames"], and a log line every few seconds).
FRAME_META_TAG = b"CVM1"
VISION_EXEC = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision")
FRAME_PIPELINE = (env("CUBEVISION_FRAME_PIPELINE") or "latest").lower()   # "legacy" = old drop-while-busy
STATS_LOG_SECS = float(env("CUBEVISION_FRAME_LOG_SECS") or 5.0)


def _torch_threads():
    try:
        import sys
        torch = sys.modules.get("torch")
        return torch.get_num_threads() if torch else None
    except Exception:
        return None


def split_frame_meta(jpeg: bytes) -> dict:
    """Metadata the relay app puts in a JPEG comment segment right after SOI:
    FF D8 FF FE <len> "CVM1" + JSON. Decoders ignore comments, so the JPEG is used as is
    and older servers / apps keep working."""
    if len(jpeg) > 10 and jpeg[:4] == b"\xff\xd8\xff\xfe":
        n = int.from_bytes(jpeg[4:6], "big")
        body = jpeg[6:4 + n]
        if body.startswith(FRAME_META_TAG):
            try:
                meta = json.loads(body[len(FRAME_META_TAG):])
                return meta if isinstance(meta, dict) else {}
            except ValueError:
                return {}
    return {}


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(q * len(s)))], 1)


class FrameStats:
    """Rolling frame-path numbers for one session. Times in ms."""
    WINDOW = 5.0          # seconds, for rates
    KEEP = 40             # processed frames kept for the per-stage medians

    def __init__(self):
        self.events: dict[str, deque] = {k: deque() for k in ("recv", "proc", "superseded", "busy_drop")}
        self.totals = {k: 0 for k in self.events}
        self.recent: deque[dict] = deque(maxlen=self.KEEP)
        self.last_meta: dict = {}
        self.last_log = time.monotonic()
        self.vision_busy_s = 0.0

    def mark(self, kind: str, now: float | None = None):
        self.events[kind].append(now if now is not None else time.monotonic())
        self.totals[kind] += 1

    def rate(self, kind: str, now: float) -> float:
        q = self.events[kind]
        while q and now - q[0] > self.WINDOW:
            q.popleft()
        return round(len(q) / self.WINDOW, 2)

    def to_dict(self) -> dict:
        now = time.monotonic()
        rates = {k: self.rate(k, now) for k in self.events}
        stages: dict[str, dict] = {}
        keys = sorted({k for r in self.recent for k in r})
        for k in keys:
            vals = [r[k] for r in self.recent if r.get(k) is not None]
            if vals:
                stages[k] = {"p50": _pct(vals, 0.5), "p90": _pct(vals, 0.9)}
        m = self.last_meta
        return {
            "pipeline": FRAME_PIPELINE,
            "received_fps": rates["recv"], "processed_fps": rates["proc"],
            "dropped_fps": round(rates["superseded"] + rates["busy_drop"], 2),
            "received_total": self.totals["recv"], "processed_total": self.totals["proc"],
            "dropped_total": self.totals["superseded"] + self.totals["busy_drop"],
            # what the phone reports in the frame metadata (null for old relay apps)
            "phone": {k: m.get(k) for k in ("app", "glasses_fps", "send_fps", "quality", "w", "h", "clock_synced")}
                     if m else None,
            "ms": stages,
            "frames_kept": len(self.recent),
        }

    def log_line(self, sid: str) -> str:
        d = self.to_dict()
        ms = d["ms"]

        def p(k):
            v = ms.get(k, {}).get("p50")
            return "-" if v is None else f"{v:.0f}"
        ph = d["phone"] or {}
        return (f"frames[{sid}] recv {d['received_fps']:.1f}/s processed {d['processed_fps']:.1f}/s "
                f"dropped {d['dropped_fps']:.1f}/s (total {d['received_total']}/{d['processed_total']}/"
                f"{d['dropped_total']}) | glasses {ph.get('glasses_fps', '-')} fps, phone send {ph.get('send_fps', '-')} fps "
                f"| p50 ms: phone_encode {p('phone_encode')} uplink {p('uplink')} wait {p('wait')} "
                f"vision {p('vision')} (det {p('det')} pose {p('pose')} colour {p('colour')} decode {p('decode')}) "
                f"apply {p('apply')} server {p('server')} age_at_apply {p('age')} (p90 "
                f"{ms.get('age', {}).get('p90', '-')})")


class FramePipe:
    """Per-session single-slot mailbox + worker."""

    def __init__(self):
        self.pending: tuple | None = None    # (jpeg, meta, t_recv_wall, t_recv_mono)
        self.wake = asyncio.Event()
        self.task: asyncio.Task | None = None


def _vision_extra(last) -> dict:
    """Per-frame detector facts for diagnostics (cube box, every stage-2 face before decoding)."""
    if last is None:
        return {}
    try:
        def face(f):
            return {"letter": f.letter, "k_abs": f.k_abs, "score": round(float(f.score), 3),
                    "sharpness": None if f.sharpness is None else round(float(f.sharpness), 2),
                    "center_inferred": f.center_inferred, "grid": f.grid}
        box = getattr(last, "box", None)
        ro = getattr(vision, "ro", None)
        return {"red_orange_split": None if ro is None or ro.split is None else
                {"split": round(ro.split, 1), "centres": [round(c, 1) for c in ro.centres], "samples": len(ro.angles)},
                "box": None if box is None else [round(float(v), 1) for v in box],
                "box_conf": round(float(getattr(last, "box_conf", 0.0)), 3),
                "decoded": [face(f) for f in getattr(last, "faces", [])],
                "raw": [face(f) for f in getattr(last, "raw", [])]}
    except Exception as e:
        return {"error": repr(e)}


FRAME_EDGE = 0.02        # a cube box this close to a frame edge (share of the frame size) is cut off


def _framing(last, image) -> str | None:
    """Which frame edge the cube is cut off at: "bottom" | "top" | "left" | "right", "" when it
    is fully in view, None when no cube was found in this frame (coach.note_framing)."""
    try:
        box = getattr(last, "box", None)
        if box is None or image is None:
            return None
        h, w = image.shape[:2]
        x0, y0, x1, y1 = (float(v) for v in box)
        over = {"bottom": y1 - (1 - FRAME_EDGE) * h, "top": FRAME_EDGE * h - y0,
                "left": FRAME_EDGE * w - x0, "right": x1 - (1 - FRAME_EDGE) * w}
        edge = max(over, key=lambda k: over[k] / (h if k in ("bottom", "top") else w))
        return edge if over[edge] >= 0 else ""
    except Exception:
        return None


def _run_vision(jpeg: bytes) -> tuple[list[dict], dict, float, dict]:
    """On the vision thread: detect + the plug-in's own stage timings (seconds)."""
    t0 = time.perf_counter()
    faces = vision.detect(jpeg)
    dt = time.perf_counter() - t0
    last = getattr(vision, "last", None)
    timings = dict(getattr(last, "timings", None) or {})
    extra = _vision_extra(last) if recorder.enabled else {}
    extra["framing"] = _framing(last, getattr(vision, "last_image", None))
    if timings.get("screen_rejected"):
        extra["screen_rejected"] = True          # only a cube on a monitor was in view
    return faces or [], timings, dt, extra


async def _vision_stage(sid: str, jpeg: bytes, t_mono: float):
    """Vision on its own thread. Returns (faces, partial timing record) or None on failure."""
    st = hub.frame_stats(sid)
    t_start = time.monotonic()
    try:
        faces, tim, dt, extra = await asyncio.get_running_loop().run_in_executor(VISION_EXEC, _run_vision, jpeg)
    except Exception:
        log.exception("vision failed")
        return None
    st.vision_busy_s += dt
    rec = {"wait": (t_start - t_mono) * 1e3, "vision": dt * 1e3,
           "det": tim["stage1"] * 1e3 if "stage1" in tim else None,
           "pose": tim["stage2"] * 1e3 if "stage2" in tim else None,
           "colour": tim["colour"] * 1e3 if "colour" in tim else None,
           "decode": tim["decode"] * 1e3 if "decode" in tim else None}
    return faces, rec, (jpeg, extra)


async def _apply_stage(sid: str, faces: list[dict], rec: dict, meta: dict, t_wall: float, t_mono: float,
                       diag: tuple | None = None) -> list[dict]:
    """Tracker + coach on the event loop; completes the frame's timing record."""
    st = hub.frame_stats(sid)
    t_vis = time.monotonic()
    sess = hub.coach(sid).session
    was_scanning = sess.phase == "scanning"
    if diag is not None and "framing" in diag[1]:
        hub.coach(sid).note_framing(diag[1]["framing"])
    hub.vision_last[sid] = vision_view.frame_summary(
        faces, screen_rejected=bool(diag and diag[1].get("screen_rejected")))
    try:
        events = await hub.coach(sid).frame(_parse_faces(faces))
    except Exception:
        log.exception("frame processing failed")
        events = []
    t_done = time.monotonic()
    st.mark("proc", t_done)
    rec["apply"] = (t_done - t_vis) * 1e3
    rec["server"] = (t_done - t_mono) * 1e3
    cap = meta.get("t")
    if isinstance(cap, (int, float)) and cap > 0:
        # the phone stamps when the SDK handed it the frame, on the server's clock when synced
        enc = float(meta.get("enc") or 0)
        rec["phone_encode"] = enc
        rec["uplink"] = max(0.0, t_wall * 1e3 - cap - enc)
        rec["age"] = t_wall * 1e3 - cap + (t_done - t_mono) * 1e3
    st.recent.append(rec)
    if diag is not None and recorder.enabled:
        recorder.frame(sid, diag[0], was_scanning=was_scanning, sess=sess, faces=faces, vision=diag[1],
                       timings=rec, meta=meta, events=events or [], stats=st.to_dict(),
                       settings=dict(hub.get_settings(sid)))
    return events


async def _process(sid: str, jpeg: bytes, meta: dict, t_wall: float, t_mono: float) -> list[dict]:
    """Vision then the coach, timed into hub.frame_stats(sid)."""
    v = await _vision_stage(sid, jpeg, t_mono)
    if v is None:
        return []
    return await _apply_stage(sid, v[0], v[1], meta, t_wall, t_mono, v[2])


async def _frame_worker(sid: str, pipe: FramePipe):
    """Newest frame -> vision; its result is applied while vision already runs on the next
    frame (at most one apply in flight, results applied in order)."""
    applying: asyncio.Task | None = None
    try:
        while True:
            await pipe.wake.wait()
            pipe.wake.clear()
            item, pipe.pending = pipe.pending, None
            if item is None:
                continue
            jpeg, meta, t_wall, t_mono = item
            v = await _vision_stage(sid, jpeg, t_mono)
            if applying is not None:
                await asyncio.gather(applying, return_exceptions=True)
                applying = None
            if v is not None:
                applying = asyncio.create_task(_apply_stage(sid, v[0], v[1], meta, t_wall, t_mono, v[2]))
    finally:
        if applying is not None:
            applying.cancel()


def submit_frame(sid: str, data: bytes):
    """A camera frame from the device socket. Never blocks the receive loop."""
    t_wall, t_mono = time.time(), time.monotonic()
    if hub.idle(sid) or sid in DEMOS:   # not started, or the full demo's virtual cube is in charge
        return
    hub.last_frame[sid] = t_mono
    st = hub.frame_stats(sid)
    st.mark("recv", t_mono)
    meta = split_frame_meta(data)
    if meta:
        st.last_meta = meta
    if FRAME_PIPELINE == "legacy":
        asyncio.create_task(_legacy_frame(sid, data, meta, t_wall, t_mono))
        return
    pipe = hub.pipes.get(sid)
    if pipe is None or pipe.task is None or pipe.task.done():
        pipe = hub.pipes[sid] = FramePipe()
        pipe.task = asyncio.create_task(_frame_worker(sid, pipe))
    if pipe.pending is not None:
        st.mark("superseded", t_mono)      # a newer frame replaces one vision never got to
    pipe.pending = (data, meta, t_wall, t_mono)
    pipe.wake.set()


async def _legacy_frame(sid: str, jpeg: bytes, meta: dict, t_wall: float, t_mono: float):
    """The original behaviour (drop frames that arrive while vision is busy), kept as a switch."""
    if hub.busy.get(sid):
        hub.frame_stats(sid).mark("busy_drop")
        return
    hub.busy[sid] = True
    try:
        await _process(sid, jpeg, meta, t_wall, t_mono)
    finally:
        hub.busy[sid] = False


async def handle_frame(sid: str, jpeg: bytes) -> list[dict]:
    """Process one frame now and return its events (REST /frame and tests)."""
    if hub.idle(sid) or sid in DEMOS:
        return []
    t_wall, t_mono = time.time(), time.monotonic()
    hub.last_frame[sid] = t_mono
    hub.frame_stats(sid).mark("recv", t_mono)
    return await _process(sid, jpeg, split_frame_meta(jpeg), t_wall, t_mono)


async def frame_stats_logger():
    while True:
        await asyncio.sleep(STATS_LOG_SECS)
        now = time.monotonic()
        for sid, st in list(hub.stats.items()):
            if now - hub.last_frame.get(sid, -1e9) < STATS_LOG_SECS + 1:
                busy = st.vision_busy_s / STATS_LOG_SECS
                st.vision_busy_s = 0.0
                log.info("%s | vision thread busy %.0f%%", st.log_line(sid), busy * 100)


async def handle_command(sid: str, msg: dict, ws: WebSocket | None = None) -> list[dict]:
    """A JSON message from a client. Events are sent by the hub; they're also returned."""
    c = hub.coach(sid)
    sess = c.session
    t = msg.get("type")
    if t == "hello":
        if ws is not None:
            # caps: this server reads frame metadata (JPEG comment) and answers clock pings
            await ws.send_json({"type": "welcome", "snapshot": hub.snapshot(sid), "caps": ["frame_meta", "clock"]})
            await ws.send_json({"type": "settings", "settings": dict(hub.get_settings(sid))})
            if hub.started.get(sid) and ws in hub.devices.get(sid, ()):
                await ws.send_json({"type": "start"})      # the web app already started: join in
        await hub.emit(sid, [])
        if sess.phase == "scanning" and not sess.scan.seen():
            c.intro()
        elif ws is not None and ws in hub.devices.get(sid, ()):
            c.resay_current()       # device reconnected mid-solve: the line in flight was lost
        return []
    if t == "clock":        # relay clock sync: echo with our wall clock (ms); only to the asker
        if ws is not None:
            await ws.send_json({"type": "clock", "t": msg.get("t"), "server": time.time() * 1e3})
        return []
    if t in ("start", "stop"):
        await hub.set_started(sid, t == "start")
        return []
    if t == "local":            # the address of the local models gateway, for every session, now
        return await hub.set_local_url(sid, str(msg.get("url") or ""))
    if t == "settings":
        await hub.set_settings(sid, {k: v for k, v in msg.items() if k != "type"})
        return []
    if t in ("speech_started", "speech_ended"):
        recorder.mic_note(sid, "coach_" + t[7:], id=msg.get("id"))      # when the line really played
        await c.ack(t, msg.get("id"))
        return []
    if t == "command":
        if msg.get("action") == "reset":
            _reset_vision()
            await hub.set_started(sid, False)       # "Start over" ends in the not-started state
        return await c.command(str(msg.get("action", "")))
    if t == "say":
        await c.user_said(str(msg.get("text", "")), typed=True)
        return []
    if t == "mic":
        hub.mic_on[sid] = bool(msg.get("on"))
        await hub.emit(sid, [])
        return []
    if t == "reset":
        _reset_vision()
        await hub.set_started(sid, False)           # back to the Start screen, glasses released, silent
        return await c.command("reset")
    if t == "config":
        if msg.get("cross_color"):
            sess.cross_color = msg["cross_color"].upper()
        if msg.get("level") in ("full", "2look"):
            await hub.set_settings(sid, {"level": msg["level"]})
        return []
    if t == "observations":
        return await c.frame(_parse_faces(msg.get("faces", [])))
    if t == "load_state":
        return await c.handle(sess.load_state(msg["state"].upper()))
    if t == "clear_conversation":
        conversation.clear(sid)
        ev = [{"type": "conversation_cleared"}]
        await hub.emit(sid, ev)
        return ev
    if t == "listen":       # legacy speech plug-in VAD control
        if hasattr(speech, "control"):
            await speech.control(sid, {"type": msg.get("action")})
        return []
    ev = [{"type": "warning", "message": f"unknown message type {t!r}"}]
    await hub.emit(sid, ev)
    return ev


async def _client_loop(ws: WebSocket, session: str, side: str):
    while True:
        msg = await ws.receive()
        if msg.get("type") == "websocket.disconnect":
            break
        if msg.get("bytes"):
            data: bytes = msg["bytes"]
            kind, payload = data[0], data[1:]
            if kind == FRAME and side == "glasses":
                submit_frame(session, payload)
            elif kind == AUDIO and (side == "glasses" or hub.audio_viewer_ok(session, ws)):
                await hub.audio(session, payload, side)
        elif msg.get("text"):
            try:
                cmd = json.loads(msg["text"])
            except json.JSONDecodeError:
                continue
            if cmd.get("type") in ("speech_started", "speech_ended"):
                # playback acks count only from the side that plays the coach (SM-13)
                out = hub.get_settings(session)["voice_output"]
                if (side == "glasses") != (out == "glasses"):
                    continue
                if side == "web" and not hub.audio_viewer_ok(session, ws):
                    continue
            if side == "glasses" and cmd.get("type") == "hello":
                # a phone reconnecting: older sockets of this session are stale (half-open)
                for old in list(hub.devices.get(session, ())):
                    if old is not ws:
                        hub.devices[session].discard(old)
                        try:
                            await asyncio.wait_for(old.close(), 0.5)
                        except Exception:
                            pass
            await handle_command(session, cmd, ws)


@app.websocket("/ws/device")
async def ws_device(ws: WebSocket, session: str = "default"):
    if not token_ok(ws.headers, ws.query_params):
        await ws.close(code=4401)
        return
    await ws.accept()
    hub.devices.setdefault(session, set()).add(ws)
    log.info("device connected to session %s", session)
    try:
        await hub.emit(session, [])
        await _client_loop(ws, session, "glasses")
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.devices.get(session, set()).discard(ws)
        if not hub.devices.get(session):      # SM-9: a newer device socket may still stream
            hub.mic_on[session] = False
        log.info("device left session %s", session)
        await hub.emit(session, [])


@app.websocket("/ws/viewer")
async def ws_viewer(ws: WebSocket, session: str = "default"):
    """The web app. May stream its own mic up as binary 0x02 + PCM16 mono 16 kHz."""
    if not token_ok(ws.headers, ws.query_params):
        await ws.close(code=4401)
        return
    await ws.accept()
    hub.viewers.setdefault(session, set()).add(ws)
    if ws.query_params.get("audio") == "1":
        hub.audio_viewer[session] = ws        # newest audio tab plays the coach and feeds the mic
    await ws.send_json({"events": [], "snapshot": hub.snapshot(session),
                        "conversation": conversation.history(session)})
    try:
        await hub.emit(session, [])    # everyone sees the new viewer count
        await _client_loop(ws, session, "web")
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.viewers.get(session, set()).discard(ws)
        if hub.audio_viewer.get(session) is ws:
            hub.audio_viewer.pop(session, None)
        try:
            await hub.emit(session, [])
        except Exception:
            pass


# ------------------------------------------------------------------ REST (testing)
class Faces(BaseModel):
    faces: list[dict]


class StateIn(BaseModel):
    state: str
    level: str = "full"
    cross_color: str = "W"


class TextIn(BaseModel):
    text: str


class CommandIn(BaseModel):
    action: str


@app.post("/api/{session}/observations")
async def post_observations(session: str, body: Faces):
    events = await handle_command(session, {"type": "observations", "faces": body.faces})
    return {"events": events, "snapshot": hub.snapshot(session)}


@app.post("/api/{session}/frame")
async def post_frame(session: str, request: Request):
    """POST a raw JPEG (Content-Type: image/jpeg) to run it through vision."""
    await handle_frame(session, await request.body())
    return hub.snapshot(session)


@app.post("/api/{session}/reset")
async def post_reset(session: str):
    await handle_command(session, {"type": "reset"})
    return hub.snapshot(session)


@app.post("/api/{session}/load_state")
async def post_state(session: str, body: StateIn):
    events = await handle_command(session, {"type": "load_state", "state": body.state})
    return {"events": events}


@app.post("/api/{session}/say")
async def post_say(session: str, body: TextIn):
    """A typed user utterance (same as saying it)."""
    await hub.coach(session).user_said(body.text, typed=True)
    return hub.snapshot(session)


@app.post("/api/{session}/command")
async def post_command(session: str, body: CommandIn):
    events = await handle_command(session, {"type": "command", "action": body.action})
    return {"events": events, "snapshot": hub.snapshot(session)}


@app.post("/api/{session}/settings")
async def post_settings(session: str, body: dict):
    await hub.set_settings(session, body)
    return hub.snapshot(session)


_DEBUG_JPEG: dict = {"key": None, "jpg": None}


@app.get("/api/vision/debug.jpg")
async def vision_debug():
    """Last frame the vision plug-in processed, with its detections drawn on it.
    Rendered off the event loop (the plug-in's lock is held for a whole inference) and only
    once per processed frame, however often the page polls."""
    fn = getattr(vision, "debug_jpeg", None)
    key = (id(getattr(vision, "last", None)), sum(st.totals["proc"] for st in hub.stats.values()))
    if fn is None:
        jpg = None
    elif _DEBUG_JPEG["key"] == key and _DEBUG_JPEG["jpg"]:
        jpg = _DEBUG_JPEG["jpg"]
    else:
        jpg = await asyncio.to_thread(fn)
        _DEBUG_JPEG.update(key=key, jpg=jpg)
    if not jpg:
        return Response(status_code=204)
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


class LocalIn(BaseModel):
    url: str = ""


@app.post("/api/local")
async def post_local(body: LocalIn, session: str = "default"):
    """Change the address of the local models gateway ("" = default)."""
    ev = await hub.set_local_url(session, body.url)
    return {"ok": not ev, "local": hub.snapshot(session)["voice"]["local"]}


@app.get("/api/diag")
async def get_diag(n: int = 10):
    """Newest scan-diagnostics runs (see cubevision/diag.py and scripts/scan_diag.py)."""
    return {"mode": recorder.mode, "dir": str(recorder.root), "runs": recorder.latest(n)}


@app.get("/api/{session}/stats")
async def get_stats(session: str):
    """Camera frame path: rates, drops and per-stage timings (ms, p50/p90 over recent frames).
    Stages: phone_encode, uplink (phone send -> server receive, incl. socket queue), wait
    (received -> vision starts), vision (det/pose/colour/decode), apply (tracker + coach),
    server (received -> applied), age (phone got the frame from the SDK -> result applied)."""
    st = hub.stats.get(session)
    return {**(st.to_dict() if st else FrameStats().to_dict()), "camera": hub.clients(session)["camera"]}


@app.get("/api/{session}/conversation")
async def get_conversation(session: str):
    return conversation.history(session)


@app.delete("/api/{session}/conversation")
async def delete_conversation(session: str):
    await handle_command(session, {"type": "clear_conversation"})
    return {"ok": True}


@app.get("/api/{session}")
async def get_session(session: str):
    return hub.snapshot(session)


@app.post("/api/validate")
async def api_validate(body: StateIn):
    return validate(body.state.upper()).to_dict()


@app.post("/api/solve")
async def api_solve(body: StateIn):
    return solve(body.state.upper(), cross_color=body.cross_color, level=body.level).to_dict()


# ------------------------------------------------------------------ simulator
# A fake "real cube" per session so the full loop can be exercised from the
# web app without glasses or a vision model.
SIM: dict[str, str] = {}


class SimIn(BaseModel):
    action: str     # demo | live_scan | scramble | next_move | wrong_move | show_all | drop | rescan
    moves: str | None = None


def _sim_turn(sid: str, move: str):
    """Apply a move given in the coach's solving frame to the simulated cube."""
    sess = hub.session(sid)
    frame = sess.solution.start_state if sess.solution else SIM[sid]
    colour = centers(frame)[move[0]]
    face = next(f for f, c in centers(SIM[sid]).items() if c == colour)
    SIM[sid] = apply(SIM[sid], face + move[1:])


def _sim_views(sid: str, faces=None) -> list[dict]:
    st = SIM[sid]
    return [observation_of(st, f, random.randrange(4)) for f in (faces or FACES)]


LIVE_SCANS: dict[str, asyncio.Task] = {}


async def _live_scan(session: str, delay: float, scramble: str | None = None, demo: bool = False):
    """Feed the scan the way a vision model would: a few stickers per frame, face by face,
    with a short pause between frames. With a scramble: new cube and reset first; without:
    re-read the current simulated cube (recovery after a drop). demo: the reset is marked
    `demo` (viewers stay on the solving screen instead of going back to Start)."""
    c = hub.coach(session)
    sess = c.session
    if scramble is not None:
        SIM[session] = "".join(DEFAULT_SCHEME[ch] for ch in apply(SOLVED, scramble))
        await hub.emit(session, [{"type": "sim", "scramble": scramble}])
        await c.handle([{**e, "demo": True} for e in sess.reset()] if demo else sess.reset())
    elif sess.phase != "scanning":
        await c.command("rescan")
    rng = random.Random()
    for _ in range(3):           # a few passes, in case a frame was missed
        for face in rng.sample(FACES, 6):
            k = rng.randrange(4)  # the camera sees each face at some random rotation
            view = observation_of(SIM[session], face, k, with_up=True)
            cells = [(r, c_) for r in range(3) for c_ in range(3) if (r, c_) != (1, 1)]
            rng.shuffle(cells)
            seen = {(1, 1)}
            for i in range(0, len(cells), 2):
                seen.update(cells[i:i + 2])
                grid = [[view["grid"][r][c_] if (r, c_) in seen else None for c_ in range(3)] for r in range(3)]
                obs = {"grid": grid, "up": view["up"]}
                hub.vision_last[session] = vision_view.frame_summary([obs])
                events = await c.frame(_parse_faces([obs]))
                if not events:
                    await hub.emit(session, [])
                if sess.phase != "scanning":
                    return
                await asyncio.sleep(delay)


def _start_live(session: str, scramble: str | None, delay: float = 0.3):
    old = LIVE_SCANS.pop(session, None)
    if old and not old.done():
        old.cancel()
    LIVE_SCANS[session] = asyncio.create_task(_live_scan(session, delay, scramble))


async def _feed_until_event(session: str, frames: int, nfaces: int = 2) -> list[dict]:
    c = hub.coach(session)
    events: list[dict] = []
    for _ in range(frames):
        ev = await c.frame(_parse_faces(_sim_views(session, random.sample("URFDLB", nfaces))))
        events += ev
        if ev:
            break
    return events


# ------------------------------------------------------------------ full demo
# One click (Settings -> "Run demo"): a virtual cube is scrambled, scanned and solved move by
# move with the real solver and the real coach voice, each move done once the coach has finished
# talking. No glasses needed; camera frames are ignored while it is in charge (submit_frame), so
# a connected pair cannot disturb it. It ends with "Start over" / Stop, or another simulator scan.
# The scramble is fixed so the demo is the same every time: a short solve (42 moves) with every
# stage in it (cross, four pairs, a one-step top face, a last-layer swap).
DEMO_SCRAMBLE = "L2 F' U2 R2 L' U B R B2 R' B2 D2 R B2 L U B' U' B2 U'"
DEMO_SCAN_DELAY_S = 0.3     # between simulated scan frames
DEMO_PAUSE_S = 0.9          # after the coach stops talking, before "the user" does the move
DEMO_WAIT_S = 25.0          # longest wait for the coach to finish a line
DEMOS: dict[str, asyncio.Task] = {}     # stays (finished) until the demo is left, see _stop_demo


def _stop_demo(sid: str) -> None:
    """Leave the demo: the real camera is listened to again."""
    t = DEMOS.pop(sid, None)
    try:
        me = asyncio.current_task()
    except RuntimeError:
        me = None
    if t is not None and t is not me and not t.done():
        t.cancel()


async def _demo_quiet(c: Coach) -> None:
    end = time.monotonic() + DEMO_WAIT_S
    while (c.busy or c.voice_state != "idle") and time.monotonic() < end:
        await asyncio.sleep(0.1)


async def _demo(session: str, scramble: str):
    c = hub.coach(session)
    sess = c.session
    await hub.set_started(session, True)        # every page leaves its Start screen; the coach talks
    c._cancel_answer()                          # as "Start over" does: nothing left from a solve before
    c._cancel_task("summary_task")
    await c.stop("reset")
    await _live_scan(session, DEMO_SCAN_DELAY_S, scramble, demo=True)
    stuck = 0
    for _ in range(400):
        if sess.phase == "solved" or stuck >= 5:
            break
        if sess.phase == "scanning":            # e.g. "scan again" by voice: show it the cube again
            await _live_scan(session, DEMO_SCAN_DELAY_S)
            stuck += 1
            continue
        await _demo_quiet(c)
        await asyncio.sleep(DEMO_PAUSE_S)
        nm = sess.next_move()
        if sess.phase != "solving" or not nm:
            stuck += 1
            continue
        _sim_turn(session, nm[0])
        await hub.emit(session, [{"type": "sim", "did": nm[0]}])
        stuck = 0 if await _feed_until_event(session, 8) else stuck + 1
    if sess.phase != "solved":
        log.warning("demo %s stopped before the end (phase %s)", session, sess.phase)


def _start_demo(session: str, scramble: str | None = None) -> str:
    scr = scramble or DEMO_SCRAMBLE
    _stop_demo(session)
    old = LIVE_SCANS.pop(session, None)
    if old and not old.done():
        old.cancel()
    DEMOS[session] = asyncio.create_task(_demo(session, scr))
    return scr


@app.post("/api/{session}/simulate")
async def simulate(session: str, body: SimIn):
    c = hub.coach(session)
    sess = c.session
    events: list[dict] = []
    if body.action == "demo":
        scr = _start_demo(session, body.moves)
        return {"events": [{"type": "sim", "scramble": scr, "demo": True}], "snapshot": hub.snapshot(session)}
    if body.action in ("live_scan", "scramble"):
        _stop_demo(session)         # a manual simulator run takes over from the demo
    if body.action == "live_scan":
        scr = body.moves or " ".join(random.choice(FACE_TURNS) for _ in range(20))
        _start_live(session, scr)
        return {"events": [{"type": "sim", "scramble": scr, "live": True}], "snapshot": hub.snapshot(session)}
    if body.action == "rescan" and session in SIM:
        _start_live(session, None)
        return {"events": [{"type": "sim", "rescan": True, "live": True}], "snapshot": hub.snapshot(session)}
    if body.action == "scramble":
        scr = body.moves or " ".join(random.choice(FACE_TURNS) for _ in range(20))
        SIM[session] = "".join(DEFAULT_SCHEME[ch] for ch in apply(SOLVED, scr))
        events.append({"type": "sim", "scramble": scr})
        await hub.emit(session, events[-1:])
        events += await c.handle(sess.reset())
        for f in FACES:  # show the faces one at a time, like a person would
            events += await c.frame(_parse_faces(_sim_views(session, [f])))
    elif body.action in ("next_move", "wrong_move") and session in SIM and sess.solution:
        nm = sess.next_move()
        if body.action == "next_move" and nm:
            mv = nm[0]
        else:
            mv = random.choice([m for m in FACE_TURNS if not nm or m[0] != nm[0][0]])
        _sim_turn(session, mv)
        events.append({"type": "sim", "did": mv})
        await hub.emit(session, events[-1:])
        # the camera sees a couple of faces after each turn (a wrong turn needs a few frames)
        events += await _feed_until_event(session, 8 if body.action == "next_move" else 16)
    elif body.action == "drop" and session in SIM:
        # the cube gets knocked about: a few random turns the tracker can't explain
        did, last = [], ""
        for _ in range(3):
            mv = random.choice([m for m in FACE_TURNS if m[0] != last])
            last = mv[0]
            face = mv  # physical face of the simulated cube
            SIM[session] = apply(SIM[session], face)
            did.append(mv)
        events.append({"type": "sim", "dropped": did})
        await hub.emit(session, events[-1:])
        if sess.phase == "solving":
            events += await _feed_until_event(session, 24, 3)
    elif body.action == "show_all" and session in SIM:
        for f in FACES:
            events += await c.frame(_parse_faces(_sim_views(session, [f])))
    return {"events": events, "snapshot": hub.snapshot(session)}


@app.get("/dashboard")
async def dashboard():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/{path:path}")
async def web(path: str):
    """The built web app when CUBEVISION_WEB_DIR is set; otherwise / is the old dashboard."""
    f = web_file("/" + path)
    if f is not None:
        return FileResponse(f, headers={"Cache-Control": "no-cache"} if f.name == "index.html" else None)
    if path == "" and WEB_DIR is None:
        return FileResponse(Path(__file__).parent / "static" / "index.html")
    return JSONResponse({"error": "not found"}, status_code=404)
