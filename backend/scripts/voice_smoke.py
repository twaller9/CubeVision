"""Live smoke test of the voice loop against a running server (real ElevenLabs + OpenAI).

    .venv/bin/uvicorn cubevision.server:app --port 8010      # in another terminal
    .venv/bin/python scripts/voice_smoke.py [--url ws://127.0.0.1:8010] [--session smoke]

1. Synthesises a spoken question as PCM 16 kHz (ElevenLabs TTS, a different voice than the coach).
2. Connects as a fake glasses device (mic_source=glasses) and as a viewer (voice_output=web), puts
   the session mid-solve with the simulator.
3. Streams the question as 0x02 chunks in real time, then 1.5 s of silence, and checks that a
   partial and a final transcript arrive and that the answer arrives as `speech` with MP3 audio
   on the viewer (and without audio on the device). Prints the latencies.
4. Barge-in: while a coach line is "playing" (the viewer acks speech_started but never
   speech_ended), streams another question and checks `stop_audio` + an answer.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cubevision.config import env, load_env  # noqa: E402
from cubevision.eleven import ElevenTTS  # noqa: E402

USER_VOICE = "JBFqnCBsd6RMkjVDRZzb"   # George: sounds nothing like the coach
CHUNK = 3200                           # 100 ms of PCM16 @ 16 kHz


class Client:
    def __init__(self, name):
        self.name = name
        self.events: list[tuple[float, dict]] = []
        self.ws = None
        self.ack_end = True

    def find(self, pred, since=0.0):
        return next(((t, e) for t, e in self.events if t >= since and pred(e)), None)

    async def wait(self, pred, since, timeout):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            hit = self.find(pred, since)
            if hit:
                return hit
            await asyncio.sleep(0.02)
        return None


async def viewer_loop(c: Client):
    async for raw in c.ws:
        msg = json.loads(raw)
        now = time.perf_counter()
        for ev in msg.get("events", []):
            c.events.append((now, ev))
            if ev["type"] == "speech":
                await c.ws.send(json.dumps({"type": "speech_started", "id": ev["id"]}))
                if c.ack_end:
                    await c.ws.send(json.dumps({"type": "speech_ended", "id": ev["id"]}))


async def device_loop(c: Client):
    async for raw in c.ws:
        c.events.append((time.perf_counter(), json.loads(raw)))


async def stream(ws, pcm: bytes, silence_s: float = 1.5) -> float:
    """Send PCM in real time; return the time the speech ended."""
    t0 = time.perf_counter()
    for i in range(0, len(pcm), CHUNK):
        await ws.send(b"\x02" + pcm[i:i + CHUNK])
        target = t0 + (i + CHUNK) / 32000
        await asyncio.sleep(max(0.0, target - time.perf_counter()))
    end = time.perf_counter()
    for _ in range(int(silence_s * 10)):
        await ws.send(b"\x02" + b"\0" * CHUNK)
        await asyncio.sleep(0.1)
    return end


async def wait_quiet(viewer: Client, timeout=20.0):
    """Until the coach has been idle for a moment."""
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        states = [e["state"] for _, e in viewer.events if e["type"] == "voice"]
        last_t = viewer.events[-1][0] if viewer.events else 0
        if (not states or states[-1] == "idle") and time.perf_counter() - last_t > 1.5:
            return
        await asyncio.sleep(0.1)


def ms(x):
    return f"{x * 1000:.0f} ms" if x is not None else "n/a"


async def main(args):
    load_env()
    key = env("ELEVENLABS_API_KEY")
    if not key:
        sys.exit("ELEVENLABS_API_KEY missing")
    tts = ElevenTTS(key, voice_id=USER_VOICE)
    q1 = await tts.pcm16k("Why do I have to turn the right side up?")
    q2 = await tts.pcm16k("Wait, which one is the front face?")
    http_base = args.url.replace("ws", "http", 1)
    sid = args.session
    token = args.token if args.token is not None else env("CUBEVISION_AUTH_TOKEN")
    tok = f"&token={token}" if token else ""
    hdr = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(base_url=http_base, timeout=60, headers=hdr) as http:
        viewer, device = Client("viewer"), Client("device")
        viewer.ws = await websockets.connect(f"{args.url}/ws/viewer?session={sid}{tok}", max_size=None)
        device.ws = await websockets.connect(f"{args.url}/ws/device?session={sid}{tok}", max_size=None)
        tasks = [asyncio.create_task(viewer_loop(viewer)), asyncio.create_task(device_loop(device))]
        await device.ws.send(json.dumps({"type": "hello", "device": "smoke", "app_version": "0",
                                         "caps": ["speech", "stop_audio", "settings"]}))
        st = {"type": "settings", "voice_output": "web", "mic_source": "glasses", "mic": "on"}
        if args.models:                       # which models answer: local (our GPU machine) or cloud
            st.update(stt=args.models, tts=args.models, llm=args.models)
        await viewer.ws.send(json.dumps(st))
        await viewer.ws.send(json.dumps({"type": "start"}))      # a session is idle until started
        if args.models:
            await asyncio.sleep(0.5)
            pv = (httpx.get(f"{http_base}/api/{sid}", headers=hdr).json().get("voice") or {}).get("providers") or {}
            print("models in use:", {k: f"{v.get('using')} ({(v.get(v.get('using') or 'cloud') or {}).get('model')})"
                                     for k, v in pv.items()})
        await device.ws.send(json.dumps({"type": "mic", "on": True}))
        await http.post(f"/api/{sid}/simulate", json={"action": "scramble", "moves": "R U R' F2 D L B2"})
        await wait_quiet(viewer)
        ok = True

        # ---------------------------------------------------------------- 1. question
        t_start = time.perf_counter()
        t_end = await stream(device.ws, q1)
        partial = await viewer.wait(lambda e: e["type"] == "transcript" and not e.get("final"), t_start, 5)
        final = await viewer.wait(lambda e: e["type"] == "transcript" and e.get("final"), t_start, 8)
        answer = await viewer.wait(lambda e: e["type"] == "speech" and e["kind"] == "answer" and e.get("audio_b64"),
                                   t_start, 15)
        dev_answer = device.find(lambda e: e["type"] == "speech" and e["kind"] == "answer", t_start)
        print("== question:", final[1]["text"] if final else None)
        print("   answer:  ", answer[1]["text"] if answer else None)
        print(f"   first partial after speech start: {ms(partial and partial[0] - t_start)}")
        print(f"   end of speech -> final transcript: {ms(final and final[0] - t_end)}")
        print(f"   final transcript -> first answer audio: {ms(final and answer and answer[0] - final[0])}")
        print(f"   end of speech -> first answer audio: {ms(answer and answer[0] - t_end)}")
        if not (partial and final and answer):
            ok = False
            print("FAIL: missing partial / final / answer")
        elif not answer[1]["audio_b64"].startswith(("SUQz", "//")):    # ID3 or MPEG frame sync
            ok = False
            print("FAIL: answer audio doesn't look like MP3")
        if dev_answer and dev_answer[1].get("audio_b64"):
            ok = False
            print("FAIL: device got audio although voice_output=web")
        await wait_quiet(viewer)

        # ---------------------------------------------------------------- 2. barge-in
        viewer.ack_end = False       # the coach's next line "keeps playing"
        t_line = time.perf_counter()
        await http.post(f"/api/{sid}/command", json={"action": "repeat"})
        line = await viewer.wait(lambda e: e["type"] == "speech", t_line, 8)
        await asyncio.sleep(0.4)
        t_start = time.perf_counter()
        stream_task = asyncio.create_task(stream(device.ws, q2))
        stop = await viewer.wait(lambda e: e["type"] == "stop_audio", t_start, 6)
        t_end = await stream_task
        viewer.ack_end = True
        final = await viewer.wait(lambda e: e["type"] == "transcript" and e.get("final"), t_start, 8)
        answer = await viewer.wait(lambda e: e["type"] == "speech" and e["kind"] == "answer", t_start, 15)
        print("== barge-in over:", line[1]["text"] if line else None)
        print(f"   speech start -> stop_audio: {ms(stop and stop[0] - t_start)}")
        print("   question:", final[1]["text"] if final else None)
        print("   answer:  ", answer[1]["text"] if answer else None)
        print(f"   end of speech -> first answer audio: {ms(answer and answer[0] - t_end)}")
        if not (line and stop and final and answer):
            ok = False
            print("FAIL: barge-in didn't stop the coach and answer")
        await wait_quiet(viewer)
        for t in tasks:
            t.cancel()
        await viewer.ws.close()
        await device.ws.close()
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8010")
    ap.add_argument("--session", default="smoke")
    ap.add_argument("--token", default=None, help="the server's access token (default: CUBEVISION_AUTH_TOKEN from .env)")
    ap.add_argument("--models", choices=["local", "cloud"], default=None,
                    help="set the session's stt / tts / llm to this before the test")
    sys.exit(asyncio.run(main(ap.parse_args())))
