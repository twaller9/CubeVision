"""Read the microphone recordings the server makes (cubevision/diag.py, data/diagnostics/*-mic).

    .venv/bin/python scripts/mic_diag.py                         # list mic runs, newest first
    .venv/bin/python scripts/mic_diag.py latest                  # timeline: what was heard, what the coach said
    .venv/bin/python scripts/mic_diag.py latest --replay local   # stream the recording to a speech-to-text
    .venv/bin/python scripts/mic_diag.py latest --replay cloud   #   provider again and compare with what was heard live
    .venv/bin/python scripts/mic_diag.py latest --replay local --from 30 --to 90

The replay runs in real time (speech-to-text decides where an utterance ends from the pauses), so
it takes as long as the stretch of audio; use --from / --to (seconds of audio) for a part of it.
Times in the timeline are seconds of *audio* (position in mic.wav), so they can be found by ear.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1] / "data" / "diagnostics"


def runs() -> list[Path]:
    return sorted((p for p in ROOT.iterdir() if p.is_dir() and (p / "mic.wav").exists()), reverse=True) \
        if ROOT.is_dir() else []


def find(name: str) -> Path:
    if Path(name).is_dir():
        return Path(name)
    rs = runs()
    if not rs:
        sys.exit(f"no mic recordings in {ROOT}")
    if name == "latest":
        return rs[0]
    hit = [p for p in rs if name in p.name]
    if not hit:
        sys.exit(f"no mic run matching {name!r}")
    return hit[0]


def load(run: Path) -> list[dict]:
    p = run / "mic.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def seconds(run: Path) -> float:
    with wave.open(str(run / "mic.wav"), "rb") as w:
        return w.getnframes() / w.getframerate()


def list_runs():
    for p in runs():
        ev = load(p)
        n = {k: sum(1 for e in ev if e["type"] == k) for k in ("final", "accepted", "coach_line", "stop_audio")}
        src = next((e for e in ev if e["type"] == "source"), {})
        print(f"{p.name:46} {seconds(p):7.1f} s audio  {src.get('side', '?'):7} {src.get('provider', '?'):5}  "
              f"heard {n['final']:3d}  accepted {n['accepted']:3d}  coach lines {n['coach_line']:3d}  barge-ins {n['stop_audio']}")
    if not runs():
        print(f"no mic recordings yet in {ROOT}")


def timeline(run: Path):
    ev = load(run)
    print(f"run {run}\n  {seconds(run):.1f} s of audio in mic.wav")
    marks = [e for e in ev if e["type"] == "mark"]
    if len(marks) > 1:
        gaps = [(b["t"] - a["t"]) - (b["audio_s"] - a["audio_s"]) for a, b in zip(marks, marks[1:])]
        lost = sum(g for g in gaps if g > 0.3)
        print(f"  wall time {marks[-1]['t'] - marks[0]['t']:.1f} s; audio missing (mic dropouts) about {lost:.1f} s")
    last_partial = None
    speaking: dict = {}
    print("\n  audio s   what")
    for e in ev:
        t, a = e["type"], e.get("audio_s", 0.0)
        if t == "partial":
            if last_partial is None:
                print(f"  {a:7.1f}   first partial ({e.get('provider')}): {e.get('text')!r}")
            last_partial = e
        elif t == "final":
            lat = f", {a - last_partial['audio_s']:.1f} s after the last partial" if last_partial else ""
            print(f"  {a:7.1f}   HEARD ({e.get('provider')}): {e.get('text')!r}{lat}")
            last_partial = None
        elif t == "accepted":
            print(f"  {a:7.1f}   -> taken as the user speaking: {e.get('text')!r}")
        elif t == "coach_line":
            speaking[e.get("id")] = e
            print(f"  {a:7.1f}   coach ({e.get('line')}): {e.get('text')!r}")
        elif t == "coach_started":
            print(f"  {a:7.1f}      playing line {e.get('id')}")
        elif t == "coach_ended":
            print(f"  {a:7.1f}      finished line {e.get('id')}")
        elif t == "stop_audio":
            print(f"  {a:7.1f}   BARGE-IN / stop ({e.get('reason')})")
        elif t == "source":
            print(f"  {a:7.1f}   mic: {e.get('side')}, speech-to-text: {e.get('provider')}")
    finals = [e for e in ev if e["type"] == "final"]
    accepted = [e for e in ev if e["type"] == "accepted"]
    print(f"\n  {len(finals)} utterances heard, {len(accepted)} taken as the user speaking "
          f"({len(finals) - len(accepted)} dropped as noise or the coach's own voice)")


async def replay(run: Path, provider: str, t_from: float, t_to: float | None):
    from cubevision.config import env, load_env
    load_env()
    from cubevision.eleven import ElevenSTT
    from cubevision.providers import LocalModels, LocalSTT
    with wave.open(str(run / "mic.wav"), "rb") as w:
        rate = w.getframerate()
        w.setpos(int(t_from * rate))
        n = int(((t_to if t_to is not None else w.getnframes() / rate) - t_from) * rate)
        pcm = w.readframes(max(0, n))
    got: list[tuple[float, str, str]] = []
    pos = {"s": t_from}

    async def on_partial(text):
        got.append((pos["s"], "partial", text))

    async def on_final(text):
        got.append((pos["s"], "final", text))
        print(f"  {pos['s']:7.1f}   {provider} heard: {text!r}", flush=True)
    if provider == "local":
        local = LocalModels.from_env()
        if local is None:
            sys.exit("local models are not set up in .env")
        await local.refresh()
        if not local.ok("stt"):
            sys.exit(f"local speech-to-text is not available ({local.note['stt']})")
        stt = LocalSTT(local, on_partial, on_final)
    else:
        key = env("ELEVENLABS_API_KEY")
        if not key:
            sys.exit("ELEVENLABS_API_KEY is not set")
        stt = ElevenSTT(key, on_partial, on_final)
    print(f"replaying {len(pcm) / 2 / rate:.1f} s of audio from {t_from:.1f} s through {provider} speech-to-text (real time)")
    t0 = time.perf_counter()
    step = rate // 10 * 2
    for i in range(0, len(pcm), step):
        await stt.feed(pcm[i:i + step])
        pos["s"] = t_from + (i + step) / 2 / rate
        await asyncio.sleep(max(0.0, t0 + (i + step) / 2 / rate - time.perf_counter()))
    for _ in range(25):                                  # let the last utterance finish
        await stt.feed(b"\0" * step)
        await asyncio.sleep(0.1)
    await stt.close()
    live = [e for e in load(run) if e["type"] == "final" and t_from <= e.get("audio_s", 0) <= (t_to or 1e9) + 3]
    print(f"\n  replay: {sum(1 for g in got if g[1] == 'final')} utterances; live at the time: {len(live)}")
    for e in live:
        print(f"  {e['audio_s']:7.1f}   live ({e.get('provider')}) heard: {e.get('text')!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--replay", choices=["local", "cloud"])
    ap.add_argument("--from", dest="t_from", type=float, default=0.0)
    ap.add_argument("--to", dest="t_to", type=float, default=None)
    a = ap.parse_args()
    if not a.run:
        return list_runs()
    run = find(a.run)
    if a.replay:
        asyncio.run(replay(run, a.replay, a.t_from, a.t_to))
    else:
        timeline(run)


if __name__ == "__main__":
    main()
