"""Latency and accuracy of the three coach models, local (our GPU machine) vs cloud.

    .venv/bin/python scripts/model_bench.py            # all three
    .venv/bin/python scripts/model_bench.py --only tts --runs 5

Uses the same client classes the server uses (providers.py, eleven.py, llm.py) and the keys /
address from .env, so the numbers include the real network path (the public tunnel for local).
- TTS: time from request to a complete MP3, for typical coach lines (nothing cached).
- LLM: time to the first spoken text and to the end of the answer, with the coach's tools;
  plus whether "next" / "repeat" style requests call the right tool.
- STT: test sentences are spoken by the cloud voice and streamed in real time; measured are the
  first partial transcript, the delay from the end of speech to the final transcript, and the
  word error rate.
"""
from __future__ import annotations

import argparse
import asyncio
import re
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cubevision.config import env, load_env  # noqa: E402

load_env()
from cubevision.coach import TOOLS  # noqa: E402
from cubevision.eleven import ElevenSTT, ElevenTTS  # noqa: E402
from cubevision.llm import OpenAILLM  # noqa: E402
from cubevision.providers import LocalModels, LocalSTT  # noqa: E402

LINES = ["Turn the side with the blue centre clockwise.",
         "Now the white side, counter-clockwise.",
         "Red side, a half turn, either way.",
         "Nice, the white cross is done! Next, the first pair: green and red.",
         "Not quite that one. Let's undo it.",
         "Hold the cube a little higher, so I can see all of it.",
         "Great, I've got the whole cube! I'll name each side by the colour of its centre piece.",
         "That's it, the cube is solved! Well done."]
QUESTIONS = [("Why did I just turn that side?", None),
             ("What are we working on right now?", None),
             ("How much is left after this step?", None),
             ("Alright I did that one, what do I do now?", "next"),
             ("Sorry, what was that move?", "repeat"),
             ("Hang on, take me back a step.", "back"),
             ("Oops, I dropped the cube and it got all mixed up.", "rescan"),
             ("Is the blue side the one opposite green?", None),
             ("That was a hard one.", None),
             ("Okay done.", "next"),
             ("Say it one more time?", "repeat"),
             ("Let's start the whole thing over.", "reset")]


def coach_instructions() -> str:
    """The coach's real system prompt with a real mid-solve session description."""
    from cubevision.coach import SYSTEM_PROMPT, Coach
    from cubevision.cube import FACES, apply
    from cubevision.solver.cfop import DEFAULT_SCHEME
    from cubevision.tracker import Session
    sess = Session(scheme=dict(DEFAULT_SCHEME), level="full")
    sess.load_state(apply("".join(DEFAULT_SCHEME[f] * 9 for f in FACES), "R U2 F' D L2 B U R' F2 D2 L U' B2 R".split()))
    for _ in range(3):                      # three moves into the cross
        sess._advance(1)

    async def nothing(_):
        return None
    return f"{SYSTEM_PROMPT}\n\nLive session:\n{Coach('bench', sess, nothing).describe()}"


SENTENCES = ["why did I just turn the red side",
             "what are we working on right now",
             "can you repeat that please",
             "go back one move",
             "which side do I turn after the blue one",
             "how many steps are left"]


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def row(name, vals, unit="s"):
    if not vals:
        return f"    {name:34} no data"
    return (f"    {name:34} median {st.median(vals):5.2f} {unit}   p90 {pct(vals, 0.9):5.2f}   "
            f"min {min(vals):5.2f}   max {max(vals):5.2f}   (n={len(vals)})")


async def bench_tts(providers, runs):
    print("\n== Text-to-speech: request -> complete MP3")
    for name, tts in providers.items():
        lat, rtf, fails = [], [], 0
        for r in range(runs):
            for line in LINES:
                text = line if r == 0 else f"{line} "[: len(line)] + " " * r      # defeat the cache
                t0 = time.perf_counter()
                audio = await tts._fetch(text)
                dt = time.perf_counter() - t0
                if not audio:
                    fails += 1
                    continue
                lat.append(dt)
                rtf.append(dt / max(tts.duration(audio, text), 0.1))
        print(f"  {name}")
        print(row("latency per line", lat))
        print(f"    {'synthesis time / audio time':34} median {st.median(rtf):5.2f}   failures {fails}" if rtf else f"    failures {fails}")


async def bench_llm(providers, runs):
    print("\n== Language model: question -> answer (streamed, with the coach's tools)")
    system = coach_instructions()
    for name, llm in providers.items():
        first, total, tool_ok, tool_n, fails, sample = [], [], 0, 0, 0, []
        wrong_tool = 0
        for r in range(runs):
            for q, want in QUESTIONS:
                t0, f, text, tools = time.perf_counter(), None, "", []
                try:
                    async for item in llm.stream(system, [{"role": "user", "content": q}], TOOLS):
                        if f is None:
                            f = time.perf_counter() - t0
                        if item[0] == "text":
                            text += item[1]
                        else:
                            tools.append(item[1])
                except Exception as e:
                    fails += 1
                    print(f"    failed: {type(e).__name__}: {str(e)[:120]}")
                    continue
                first.append(f if f is not None else time.perf_counter() - t0)
                total.append(time.perf_counter() - t0)
                if want:
                    tool_n += 1
                    tool_ok += want in tools
                elif tools:
                    wrong_tool += 1
                if r == 0:
                    sample.append((q, text.strip()[:110], tools))
        print(f"  {name} ({getattr(llm, 'model', '?')})")
        print(row("time to first output", first))
        print(row("time to complete answer", total))
        print(f"    {'right tool called':34} {tool_ok}/{tool_n}   tool called on a plain question: {wrong_tool}   failures {fails}")
        for q, a, tl in sample:
            print(f"      Q: {q}  ->  {a!r} {tl or ''}")


def wer(ref: str, hyp: str) -> float:
    norm = lambda s: re.sub(r"[^a-z0-9' ]", "", s.lower()).split()   # noqa: E731
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)


async def bench_stt(make, clips, runs):
    print("\n== Speech-to-text: real-time stream of spoken test sentences")
    silence = b"\0" * 3200
    for name, factory in make.items():
        first_partial, final_lat, errs, misses, sample = [], [], [], 0, []
        for r in range(runs):
            for text, pcm in clips:
                got: dict = {}
                t = {"start": 0.0, "end": 0.0}

                async def on_partial(s, got=got):
                    got.setdefault("partial_t", time.perf_counter())

                async def on_final(s, got=got):
                    if "final" not in got:
                        got["final"], got["final_t"] = s, time.perf_counter()
                stt = factory(on_partial, on_final)
                for _ in range(5):                               # lead-in silence (also opens the stream)
                    await stt.feed(silence)
                    await asyncio.sleep(0.1)
                t["start"] = time.perf_counter()
                for i in range(0, len(pcm), 3200):
                    await stt.feed(pcm[i:i + 3200])
                    await asyncio.sleep(0.1)
                t["end"] = time.perf_counter()
                for _ in range(40):                              # trailing silence until the final arrives
                    if "final" in got:
                        break
                    await stt.feed(silence)
                    await asyncio.sleep(0.1)
                await stt.close()
                if "final" not in got:
                    misses += 1
                    continue
                final_lat.append(got["final_t"] - t["end"])
                if "partial_t" in got:
                    first_partial.append(got["partial_t"] - t["start"])
                errs.append(wer(text, got["final"]))
                if r == 0:
                    sample.append((text, got["final"]))
        print(f"  {name}")
        print(row("first partial after speech starts", first_partial))
        print(row("final after speech ends", final_lat))
        print(f"    {'word error rate':34} mean {100 * st.mean(errs):4.1f}%   no final transcript: {misses}" if errs
              else f"    no final transcript: {misses}")
        for ref, hyp in sample:
            print(f"      said: {ref!r}  heard: {hyp!r}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="tts,llm,stt")
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    el, oa = env("ELEVENLABS_API_KEY"), env("OPENAI_API_KEY")
    local = LocalModels.from_env()
    if local is not None:
        await local.refresh()
        print(f"local gateway: {local.url}  up: {local.up}")
    cloud_tts = ElevenTTS(el) if el else None
    if "tts" in a.only:
        p = {}
        if local and local.ok("tts"):
            p["local  Kokoro-82M"] = local.tts
        if cloud_tts:
            p["cloud  ElevenLabs Flash v2.5"] = cloud_tts
        await bench_tts(p, a.runs)
    if "llm" in a.only:
        p = {}
        if local and local.ok("llm"):
            p["local "] = local.llm
        if oa:
            p["cloud "] = OpenAILLM(oa)
        await bench_llm(p, a.runs)
    if "stt" in a.only and cloud_tts:
        clips = [(s, await cloud_tts.pcm16k(s)) for s in SENTENCES]
        m = {}
        if local and local.ok("stt"):
            m["local  Parakeet-TDT 0.6B v2"] = lambda p, f: LocalSTT(local, p, f)
        if el:
            m["cloud  ElevenLabs Scribe"] = lambda p, f: ElevenSTT(el, p, f)
        await bench_stt(m, clips, max(1, a.runs - 1))


if __name__ == "__main__":
    asyncio.run(main())
