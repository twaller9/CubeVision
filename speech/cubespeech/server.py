"""CubeVision speech service: Parakeet-TDT STT + Kokoro TTS + Silero VAD.

Runs as its own process (heavy torch/NeMo deps stay out of the main backend):

    cd speech && .venv/bin/uvicorn cubespeech.server:app --host 127.0.0.1 --port 8001

HTTP
    GET  /health                      -> {"stt": bool, "tts": bool, ...}
    POST /tts   {"text", "voice"?, "speed"?, "format"?: "wav" | "mp3"}  -> audio/wav (24 kHz mono PCM16) or audio/mpeg
    POST /stt   body = raw PCM16 mono 16 kHz (or a WAV file) -> {"text": "..."}

WebSocket /ws/listen   (hands-free, server-side VAD)
    client -> server, binary:  PCM16 mono 16 kHz, any chunk size
    client -> server, text:    {"type": "reset"} | {"type": "pause"} | {"type": "resume"}
    server -> client, text:
        {"type": "speech_start"}
        {"type": "partial", "text": "..."}             the utterance so far, about every 0.4 s while speaking
        {"type": "speech_end"}                         utterance closed, transcribing
        {"type": "transcript", "text": "...", "audio_s": 1.8, "latency_s": 0.12}

Environment
    CUBESPEECH_STT_MODEL   default nvidia/parakeet-tdt-0.6b-v2
    CUBESPEECH_STT_DEVICE  default auto      (cuda = fp16 on GPU; auto = cuda when enough VRAM is free, else cpu)
    CUBESPEECH_TTS_DEVICE  default auto      (Kokoro is real-time on CPU too)
    CUBESPEECH_PARTIAL_S   default 0.4       seconds between partial transcripts (0 = none)
    CUBESPEECH_VOICE       default af_heart
    CUBESPEECH_SPEED       default 1.0

Not reachable from outside by itself: bind it to 127.0.0.1 and put cubespeech.gateway (bearer
key) in front of it.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from .models import STT, STT_RATE, TTS, Segmenter, pcm16_to_float

log = logging.getLogger("cubespeech")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

models: dict[str, object] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    models["stt"] = await asyncio.to_thread(STT)
    models["tts"] = await asyncio.to_thread(TTS)
    yield
    models.clear()


app = FastAPI(title="CubeVision speech", lifespan=lifespan)


def stt() -> STT:
    return models["stt"]  # type: ignore[return-value]


def tts():
    return models["tts"]  # type: ignore[return-value]


@app.get("/health")
async def health():
    return {"stt": "stt" in models, "tts": "tts" in models,
            "stt_model": getattr(models.get("stt"), "name", None), "tts_model": getattr(models.get("tts"), "name", None),
            "stt_device": getattr(models.get("stt"), "device", None),
            "tts_device": getattr(models.get("tts"), "device", None)}


class TTSIn(BaseModel):
    text: str
    voice: str | None = None
    speed: float | None = None
    format: str = "wav"


@app.post("/tts")
async def post_tts(body: TTSIn):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "empty text")
    t = time.perf_counter()
    fmt = "mp3" if body.format == "mp3" else "wav"
    audio = await asyncio.to_thread(tts().synthesize, text, body.voice, body.speed)
    data = await asyncio.to_thread(tts().encode, audio, fmt)
    dt = time.perf_counter() - t
    audio_s = audio.size / tts().rate
    log.info("tts %.2fs for %.1fs of audio  %r", dt, audio_s, text[:60])
    return Response(data, media_type="audio/mpeg" if fmt == "mp3" else "audio/wav",
                    headers={"X-Synth-Seconds": f"{dt:.3f}", "X-Audio-Seconds": f"{audio_s:.2f}"})


@app.post("/stt")
async def post_stt(request: Request):
    data = await request.body()
    if data[:4] == b"RIFF":
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if rate != STT_RATE:
            raise HTTPException(400, f"WAV must be {STT_RATE} Hz mono, got {rate} Hz")
    else:
        audio = pcm16_to_float(data)
    t = time.perf_counter()
    text = await asyncio.to_thread(stt().transcribe, audio)
    return {"text": text, "audio_s": round(audio.size / STT_RATE, 2),
            "latency_s": round(time.perf_counter() - t, 3)}


@app.websocket("/ws/listen")
async def ws_listen(ws: WebSocket):
    await ws.accept()
    seg = await asyncio.to_thread(Segmenter)
    paused = False
    queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue()

    async def transcriber():
        # Transcribe utterances in order without blocking audio intake.
        while (audio := await queue.get()) is not None:
            t = time.perf_counter()
            try:
                text = await asyncio.to_thread(stt().transcribe, audio)
            except Exception:
                log.exception("transcription failed")
                continue
            lat = time.perf_counter() - t
            log.info("stt %.2fs audio in %.2fs  %r", audio.size / STT_RATE, lat, text)
            if text:
                await ws.send_json({"type": "transcript", "text": text,
                                    "audio_s": round(audio.size / STT_RATE, 2),
                                    "latency_s": round(lat, 3)})

    partial_every = float(os.environ.get("CUBESPEECH_PARTIAL_S", "0.4"))
    live = {"busy": False, "last": 0.0, "n": 0}

    async def partial(audio: np.ndarray, n: int):
        """Transcribe the utterance so far. Skipped while one is already running; dropped when
        the utterance has ended meanwhile (the final transcript is what counts then)."""
        try:
            text = await asyncio.to_thread(stt().transcribe, audio)
            if text and live["n"] == n:
                await ws.send_json({"type": "partial", "text": text})
        except Exception:
            log.exception("partial transcription failed")
        finally:
            live["busy"] = False

    worker = asyncio.create_task(transcriber())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if paused:
                    continue
                for kind, audio in await asyncio.to_thread(seg.feed, msg["bytes"]):
                    if kind == "start":
                        live["last"] = time.perf_counter()
                        await ws.send_json({"type": "speech_start"})
                    else:
                        live["n"] += 1                  # partials still running are stale now
                        await ws.send_json({"type": "speech_end"})
                        if audio is not None:
                            queue.put_nowait(audio)
                now = time.perf_counter()
                if partial_every > 0 and seg.speaking and not live["busy"] and now - live["last"] >= partial_every:
                    so_far = seg.current()
                    if so_far is not None and so_far.size >= STT_RATE // 3:
                        live["busy"], live["last"] = True, now
                        asyncio.create_task(partial(so_far, live["n"]))
            elif msg.get("text"):
                cmd = json.loads(msg["text"]).get("type")
                if cmd in ("reset", "pause"):
                    seg.reset()
                paused = cmd == "pause" or (paused and cmd != "resume")
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        queue.put_nowait(None)
        try:
            await asyncio.wait_for(worker, timeout=30)
        except Exception:
            worker.cancel()
