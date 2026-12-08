"""OpenAI Responses API client for the coach's answers (default model gpt-6-luna).

    OPENAI_API_KEY             required (from the environment or .env)
    CUBEVISION_OPENAI_MODEL    default gpt-6-luna
    CUBEVISION_LLM_EFFORT      reasoning effort, default "none" (lowest latency)

`stream()` yields ("text", delta) and ("tool", name, args) items as they arrive.
"""
from __future__ import annotations

import json
import logging
import time
from typing import AsyncIterator

import httpx

from .config import env

log = logging.getLogger("cubevision.llm")

DEFAULT_MODEL = "gpt-6-luna"
URL = "https://api.openai.com/v1/responses"


def tool(name: str, description: str) -> dict:
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}


class OpenAILLM:
    def __init__(self, api_key: str, model: str | None = None, effort: str | None = None,
                 temperature: float = 0.6, max_output_tokens: int = 300):
        self.model = model or env("CUBEVISION_OPENAI_MODEL") or DEFAULT_MODEL
        self.effort = effort or env("CUBEVISION_LLM_EFFORT") or "none"
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.http = httpx.AsyncClient(headers={"Authorization": f"Bearer {api_key}"},
                                      timeout=httpx.Timeout(30, connect=5))
        self._warmed = -1e9

    def _body(self, instructions: str, messages: list[dict], tools: list[dict] | None, **extra) -> dict:
        body = {"model": self.model, "instructions": instructions,
                "input": [{"role": m["role"], "content": m["content"]} for m in messages],
                "max_output_tokens": self.max_output_tokens, "reasoning": {"effort": self.effort},
                "temperature": self.temperature, "store": False}
        if tools:
            body["tools"] = tools
        body.update(extra)
        return body

    async def warm(self) -> None:
        """Open (or keep open) the TLS connection so the next request starts fast."""
        now = time.monotonic()
        if now - self._warmed < 20:
            return
        self._warmed = now
        try:
            await self.http.get("https://api.openai.com/v1/models/" + self.model)
        except Exception:
            pass

    async def stream(self, instructions: str, messages: list[dict],
                     tools: list[dict] | None = None) -> AsyncIterator[tuple]:
        body = self._body(instructions, messages, tools, stream=True)
        t0 = time.perf_counter()
        first = None
        async with self.http.stream("POST", URL, json=body) as r:
            if r.status_code != 200:
                detail = (await r.aread())[:300]
                raise RuntimeError(f"OpenAI {r.status_code}: {detail!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    d = json.loads(line[5:])
                except json.JSONDecodeError:
                    continue
                t = d.get("type")
                if t == "response.output_text.delta":
                    if first is None:
                        first = time.perf_counter() - t0
                    yield ("text", d.get("delta", ""))
                elif t == "response.output_item.done" and d.get("item", {}).get("type") == "function_call":
                    item = d["item"]
                    try:
                        args = json.loads(item.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    yield ("tool", item.get("name", ""), args)
                elif t in ("response.failed", "error"):
                    raise RuntimeError(f"OpenAI stream error: {json.dumps(d)[:300]}")
        log.info("LLM stream: first text %.2fs, total %.2fs", first or -1, time.perf_counter() - t0)

    async def complete_json(self, instructions: str, prompt: str, schema: dict, name: str = "result") -> dict:
        body = self._body(instructions, [{"role": "user", "content": prompt}], None,
                          text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}})
        r = await self.http.post(URL, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"OpenAI {r.status_code}: {r.text[:300]}")
        d = r.json()
        for item in d.get("output", []):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") == "output_text":
                        return json.loads(c["text"])
        raise RuntimeError("OpenAI returned no text")
