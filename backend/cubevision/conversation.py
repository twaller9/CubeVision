"""Conversation log per session: what the user said and what the agent said.

Kept in memory for fast access (viewers get the history when they connect, the LLM
gets recent turns as context) and appended to a JSONL file so it survives restarts:

    $CUBEVISION_DATA/conversations/<session>.jsonl     (default backend/data/)

Each line / record: {"id": 3, "ts": 1796161988.1, "role": "user"|"agent", "text": "...", "kind": "transcript"}
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import deque
from pathlib import Path

log = logging.getLogger("cubevision")

MAX_IN_MEMORY = 500
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "conversations"


class ConversationStore:
    def __init__(self, directory: Path | str | None = None):
        env = os.environ.get("CUBEVISION_DATA")
        self.dir = Path(directory) if directory else (Path(env) / "conversations" if env else DEFAULT_DIR)
        self.logs: dict[str, deque[dict]] = {}
        self.next_id: dict[str, int] = {}

    def _path(self, sid: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", sid)[:64] or "default"
        return self.dir / f"{safe}.jsonl"

    def _load(self, sid: str) -> deque[dict]:
        if sid in self.logs:
            return self.logs[sid]
        log_ = deque(maxlen=MAX_IN_MEMORY)
        last_id = 0
        path = self._path(sid)
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                log_.append(rec)
                last_id = max(last_id, rec.get("id", 0))
        self.logs[sid], self.next_id[sid] = log_, last_id + 1
        return log_

    def add(self, sid: str, role: str, text: str, kind: str = "") -> dict:
        log_ = self._load(sid)
        rec = {"id": self.next_id[sid], "ts": round(time.time(), 3), "role": role, "text": text, "kind": kind}
        self.next_id[sid] += 1
        log_.append(rec)
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with self._path(sid).open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            log.exception("could not persist conversation for %s", sid)
        return rec

    def history(self, sid: str, limit: int | None = None) -> list[dict]:
        items = list(self._load(sid))
        return items[-limit:] if limit else items

    def clear(self, sid: str) -> None:
        self.logs[sid] = deque(maxlen=MAX_IN_MEMORY)
        self.next_id[sid] = 1
        try:
            self._path(sid).unlink(missing_ok=True)
        except OSError:
            log.exception("could not delete conversation for %s", sid)

    def record_events(self, sid: str, events: list[dict]) -> None:
        """Log every spoken line (`speech`) and final user transcript, tagging each event with its
        record as `utterance` so clients can append it (and de-duplicate by id)."""
        for ev in events:
            t = ev.get("type")
            if t == "transcript" and ev.get("text"):
                if ev.get("final") is not False:       # partial transcripts aren't logged
                    ev["utterance"] = self.add(sid, ev.get("role", "user"), ev["text"], "transcript")
            elif t == "speech" and ev.get("text"):
                ev["utterance"] = self.add(sid, "agent", ev["text"], ev.get("kind", "coach"))
            elif ev.get("say") and t != "move":       # legacy events (old speech plug-ins)
                ev["utterance"] = self.add(sid, "agent", ev["say"], t or "")


store = ConversationStore()
