"""The voice agent's brain: a local LLM behind an OpenAI-compatible API (llama.cpp).

    CUBEVISION_LLM_URL     default http://127.0.0.1:8080/v1   ("off" = echo replies)
    CUBEVISION_LLM_MODEL   default unsloth/Qwen3.5-9B-GGUF:Q8_0
                           ("auto" = whichever model the server reports as loaded)
    CUBEVISION_LLM_THINK   default 0 (Qwen-style thinking off: it costs seconds per reply)

Each reply gets a system prompt, a plain-English summary of the live cube session,
and the recent conversation (from conversation.store), then the user's words.
"""
from __future__ import annotations

import logging
import os
import re
import time

import httpx

from .conversation import store
from .solver.cfop import COLOR_NAMES, speak_move

log = logging.getLogger("cubevision.agent")

HISTORY_TURNS = 16
DEFAULT_MODEL = "unsloth/Qwen3.5-9B-GGUF:Q8_0"

SYSTEM_PROMPT = """\
You are CubeVision, a friendly, encouraging Rubik's cube coach. You talk to the user \
through smart glasses while they hold a real cube, and everything you write is read \
aloud by a text-to-speech voice.

How to answer:
- One to three short sentences, conversational. Never use markdown, lists, emoji or symbols.
- Never write cube notation like R' or F2. Say moves in words the way the coach does: \
"right up", "right down", "top left", "top right", "front clockwise", \
"front counter-clockwise", "left twice".
- Use the live session below to answer questions about what to do next and why. \
The user's speech is transcribed automatically, so it may have small errors; go with \
the most likely meaning.
- The coach's own instructions (lines from the assistant such as steps and moves) are \
spoken automatically. Don't repeat the whole solution unless asked.
- If you don't know something, say so briefly."""


def _say_moves(moves: list[str]) -> str:
    return ", ".join(speak_move(m) for m in moves)


def describe(snapshot: dict | None) -> str:
    """Summarise a tracker snapshot for the LLM."""
    if not snapshot:
        return "No cube session yet."
    phase = snapshot.get("phase", "scanning")
    if phase == "scanning" or not snapshot.get("solution"):
        seen = [COLOR_NAMES.get(c, c) for c in snapshot.get("faces_seen", [])]
        missing = [COLOR_NAMES.get(c, c) for c in snapshot.get("missing", [])]
        return (f"Phase: scanning the cube. Sides seen so far: {', '.join(seen) or 'none'}. "
                f"Still need to see: {', '.join(missing) or 'nothing'}.")
    sol = snapshot["solution"]
    steps = sol.get("steps", [])
    total = sum(len(s["moves"]) for s in steps)
    pos = snapshot.get("move_index", 0)
    lines = [f"Holding: {sol.get('orientation', {}).get('say', '')}",
             f"Solution: {total} moves in {len(steps)} steps. Moves done: {pos}. "
             f"Moves remaining, including the next one: {max(total - pos, 0)}."]
    if phase == "solved" or pos >= total:
        lines.append("The cube is solved.")
        return "\n".join(lines)
    start = 0
    for i, st in enumerate(steps):
        n = len(st["moves"])
        if pos < start + n:
            done = pos - start
            lines += [
                f"Current step {i + 1} of {len(steps)}: {st['title']} ({st['phase']}).",
                f"Step moves: {_say_moves(st['moves'])}.",
                f"Done {done} of {n} moves in this step. Next move: {speak_move(st['moves'][done])}.",
                f"Why: {st.get('explanation', '').strip()}",
            ]
            if st.get("case"):
                lines.append(f"Case: {st['case']}.")
            if st.get("learn_more"):
                lines.append(f"Tip: {st['learn_more']}")
            rest = [s["title"] for s in steps[i + 1:]]
            if rest:
                lines.append(f"Steps after this: {'; '.join(rest)}.")
            break
        start += n
    return "\n".join(lines)


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"[*_#`>|]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


class Agent:
    def __init__(self):
        url = os.environ.get("CUBEVISION_LLM_URL", "http://127.0.0.1:8080/v1").rstrip("/")
        self.enabled = url.lower() != "off"
        model = os.environ.get("CUBEVISION_LLM_MODEL") or DEFAULT_MODEL
        self.auto_model = model.lower() == "auto"
        self.model = None if self.auto_model else model
        self.think = os.environ.get("CUBEVISION_LLM_THINK", "0") == "1"
        self.http = httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(60, connect=5))
        log.info("Agent LLM: %s", url if self.enabled else "off (echo)")

    async def _model(self) -> str:
        if self.model:
            return self.model
        r = await self.http.get("/models")
        r.raise_for_status()
        models = r.json().get("data", [])
        loaded = [m for m in models if (m.get("status") or {}).get("value") == "loaded"]
        pick = (loaded or models or [{}])[0].get("id")
        if not pick:
            raise RuntimeError("LLM server reports no models")
        log.info("Agent using model %s", pick)
        self.model = pick
        return pick

    def messages(self, sid: str, snapshot: dict | None) -> list[dict]:
        system = f"{SYSTEM_PROMPT}\n\nLive session:\n{describe(snapshot)}"
        msgs: list[dict] = [{"role": "system", "content": system}]
        # history already ends with the user's latest utterance (logged before we're called)
        for rec in store.history(sid, HISTORY_TURNS):
            role = "user" if rec["role"] == "user" else "assistant"
            if msgs[-1]["role"] == role:  # merge runs, e.g. several coaching lines in a row
                msgs[-1]["content"] += "\n" + rec["text"]
            else:
                msgs.append({"role": role, "content": rec["text"]})
        return msgs

    async def reply(self, sid: str, text: str, snapshot: dict | None) -> str | None:
        if not self.enabled:
            return text
        msgs = self.messages(sid, snapshot)
        if msgs[-1]["role"] != "user":
            msgs.append({"role": "user", "content": text})
        t = time.perf_counter()
        try:
            body = {"model": await self._model(), "messages": msgs, "max_tokens": 200 if not self.think else 2000,
                    "temperature": 0.6, "chat_template_kwargs": {"enable_thinking": self.think}}
            r = await self.http.post("/chat/completions", json=body)
            if r.status_code == 404 and self.model and self.auto_model:
                self.model = None  # router swapped models; re-detect once
                body["model"] = await self._model()
                r = await self.http.post("/chat/completions", json=body)
            r.raise_for_status()
            out = _clean(r.json()["choices"][0]["message"].get("content") or "")
        except Exception as e:
            log.warning("LLM request failed: %s", e)
            return "Sorry, I can't reach my brain right now."
        log.info("LLM %.2fs: %r -> %r", time.perf_counter() - t, text, out)
        return out or None
