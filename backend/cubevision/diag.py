"""Scan diagnostics: everything needed to debug a cube-reading attempt after the fact.

While a session is scanning, every frame the server processes is saved with what vision saw in
it and what the scan assembler thought at that moment. One directory per scan attempt:

    data/diagnostics/<YYYYmmdd-HHMMSS>-<session>/
        frames/000001.jpg ...   the JPEGs exactly as the phone sent them
        frames.jsonl            one line per processed frame (see ScanRecorder.frame)
        events.jsonl            session events outside the frame path (reset, lost, settings...)
        summary.json            how the attempt went (rewritten every few seconds and at the end)

A run ends when the scan locks ("locked"), the session is reset ("reset"; the next frame starts
a new run), it leaves scanning otherwise ("ended") or no frame arrives for GAP_SECS ("abandoned").
Each frame line has `display_state` (what the web cube was sent; while scanning the legal-cube
constrained `ScanBuffer.partial_state()`) and `scan.vote_state` (the raw per-sticker vote).

Read a run with `scripts/scan_diag.py` (timeline, per-sticker accuracy against a known
scramble, offline replay through the current code).

While solving (mode "all", the default) frames are recorded the same way into runs of their own
(summary "kind": "solve"), each frame with the tracker's state: plan position, pending undo
moves, how badly the believed cube fits and the best alternatives (Session.track_debug).

Microphone audio that reaches speech-to-text (never while the mic is muted) is recorded too, in
runs of their own (summary "kind": "mic"):

    data/diagnostics/<YYYYmmdd-HHMMSS>-<session>-mic/
        mic.wav       PCM16 mono 16 kHz, exactly what speech-to-text was fed
        mic.jsonl     timeline: where each second of wall time falls in the audio, every raw
                      partial / final transcript with its provider, what the coach then accepted,
                      and when each coach line started and stopped playing (for echo analysis)
        summary.json

A new mic run starts after 30 s without audio and every 10 minutes. Read them with
`scripts/mic_diag.py`. CUBEVISION_DIAG_AUDIO=off keeps frames but records no audio.

Env: CUBEVISION_DIAG = all (default) | scan (only while scanning) | off
     CUBEVISION_DIAG_DIR (default backend/data/diagnostics), CUBEVISION_DIAG_MAX_MB (default 3000;
     oldest runs are deleted to stay under it).

Disk writes happen on one background thread fed by a bounded queue, so recording never slows
the frame path; if the disk can't keep up, frames are skipped and counted in summary.json.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import struct
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .config import BACKEND_DIR, env

log = logging.getLogger("cubevision.diag")
GAP_SECS = 30.0          # no scanning frame for this long -> the next one starts a new run
SUMMARY_SECS = 3.0


def _mode() -> str:
    m = (env("CUBEVISION_DIAG") or "").lower()
    if m in ("off", "0", "no", "false"):
        return "off"
    if m in ("scan", "all"):
        return m
    return ""       # not set: "scan" for the real server, off inside the test suite


def _jsonable(o):
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    try:
        return float(o)
    except Exception:
        return repr(o)


def _dumps(d) -> str:
    return json.dumps(d, default=_jsonable, separators=(",", ":"))


def scan_debug(sess) -> dict:
    """What the scan assembler believes right now (cheap: uses its caches). Never raises."""
    try:
        scan = sess.scan
        # partial_state: what the web cube shows (legal-cube constrained); vote_state: the raw
        # per-sticker majority it was derived from (may be an impossible cube)
        out: dict = {"seen": scan.seen(), "missing": scan.missing(), "partial_state": scan.partial_state(),
                     "vote_state": scan.vote_state(),
                     "stable_n": scan.stable_n, "stable_state": scan.stable_state, "faces": {}}
        for col, obs in scan.obs.items():
            f = {"views": len(obs), "views_with_rotation_hint": sum(1 for o in obs if o.k is not None)}
            try:
                m = scan._model(col)
                if m is not None:
                    f["anchored"] = bool(m.anchored)
                    f["n_soft"] = int(m.n_soft)
                    f["views_used"] = int(m.n)
                    f["views_dropped"] = int(m.n_dropped)
            except Exception:
                pass
            out["faces"][col] = f
        res = scan._fit_cache          # the AssemblyResult of this frame's step()
        if res is not None:
            out["assembly"] = {"ok": res.ok, "state": res.state, "margin": round(float(res.margin), 2),
                               "disagree": res.disagree, "ambiguous": res.ambiguous,
                               "incomplete": res.incomplete, "missing_faces": res.missing_faces,
                               "errors": res.errors}
        return out
    except Exception as e:      # diagnostics must never break the frame path
        return {"error": repr(e)}


def _display_state(sess) -> str | None:
    """snapshot.display_state after this frame (what the web cube was sent). Never raises."""
    try:
        if getattr(sess, "solution", None):
            return sess.actual_state()
        return sess.scan.partial_state()
    except Exception:
        return None


def _track_debug(sess) -> dict | None:
    try:
        return sess.track_debug() if hasattr(sess, "track_debug") else None
    except Exception as e:
        return {"error": repr(e)}


def _trim_event(ev: dict) -> dict:
    """Events as recorded: no audio, no bulky legacy payloads."""
    out = {}
    for k, v in ev.items():
        if k in ("audio_b64", "solution", "utterance"):
            continue
        out[k] = v
    return out


MIC_RATE = 16000
MIC_GAP_SECS = 30.0      # no mic audio for this long -> the next chunk starts a new mic run
MIC_MAX_SECS = 600.0     # ...and so does ten minutes of recording


def _wav_append(path: Path, pcm: bytes) -> None:
    """Append PCM16 mono 16 kHz to a WAV file, keeping its header valid after every write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "wb" if new else "r+b") as f:
        if new:
            f.write(b"RIFF" + struct.pack("<I", 36) + b"WAVEfmt " +
                    struct.pack("<IHHIIHH", 16, 1, 1, MIC_RATE, MIC_RATE * 2, 2, 16) + b"data" + struct.pack("<I", 0))
        f.seek(0, 2)
        f.write(pcm)
        n = f.tell() - 44
        f.seek(4)
        f.write(struct.pack("<I", 36 + n))
        f.seek(40)
        f.write(struct.pack("<I", n))


class _MicRun:
    def __init__(self, root: Path, sid: str):
        self.t0 = time.time()
        self.mono0 = time.monotonic()
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sid)[:40]
        self.dir = root / f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(self.t0))}-{safe}-mic"
        n = 2
        while self.dir.exists():
            self.dir = root / f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(self.t0))}-{safe}-mic-{n}"
            n += 1
        self.samples = 0
        self.last = self.mono0
        self.last_mark = -1.0
        self.last_summary = 0.0
        self.counts: dict[str, int] = {}
        self.side = self.provider = None

    def now(self) -> float:
        return round(time.monotonic() - self.mono0, 3)


class _Run:
    def __init__(self, root: Path, sid: str, info: dict):
        self.sid = sid
        self.t0 = time.time()
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sid)[:40]
        self.dir = root / f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(self.t0))}-{safe}"
        self.n = 0
        self.skipped = 0
        self.last_t = time.monotonic()
        self.last_summary = 0.0
        self.closed = False
        self.summary: dict = {"session": sid, "started": self.t0,
                              "started_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)),
                              "outcome": "in_progress", **info}


class ScanRecorder:
    def __init__(self, root: Path | None = None, mode: str | None = None, max_mb: float | None = None):
        self._explicit = mode or _mode()
        self.root = Path(root or env("CUBEVISION_DIAG_DIR") or BACKEND_DIR / "data" / "diagnostics")
        self.max_bytes = float(max_mb if max_mb is not None else (env("CUBEVISION_DIAG_MAX_MB") or 3000)) * 1e6
        self.runs: dict[str, _Run] = {}
        self.mics: dict[str, _MicRun] = {}
        self._dirs: set[Path] = set()      # run directories opened by this process (names are per second)
        self.q: queue.Queue = queue.Queue(maxsize=400)
        self.thread: threading.Thread | None = None
        self.info: dict = {}           # static facts for summary.json (set by the server)

    @property
    def mode(self) -> str:
        if self._explicit:
            return self._explicit
        return "off" if "PYTEST_CURRENT_TEST" in os.environ else "all"

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    # ------------------------------------------------------------------ writer thread
    def _put(self, job) -> bool:
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._writer, name="diag-writer", daemon=True)
            self.thread.start()
        try:
            self.q.put_nowait(job)
            return True
        except queue.Full:
            return False

    def _writer(self):
        while True:
            job = self.q.get()
            try:
                kind = job[0]
                if kind == "bytes":
                    job[1].parent.mkdir(parents=True, exist_ok=True)
                    job[1].write_bytes(job[2])
                elif kind == "line":
                    job[1].parent.mkdir(parents=True, exist_ok=True)
                    with open(job[1], "a") as f:
                        f.write(job[2] + "\n")
                elif kind == "text":
                    job[1].parent.mkdir(parents=True, exist_ok=True)
                    tmp = job[1].with_suffix(".tmp")
                    tmp.write_text(job[2])
                    tmp.replace(job[1])
                elif kind == "wav":
                    _wav_append(job[1], job[2])
                elif kind == "prune":
                    self._prune(job[1])
            except Exception:
                log.exception("diagnostics write failed")
            finally:
                self.q.task_done()

    def _prune(self, keep: Path):
        try:
            runs = sorted(p for p in self.root.iterdir() if p.is_dir())
        except FileNotFoundError:
            return
        sizes = {p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) for p in runs}
        total = sum(sizes.values())
        for p in runs:
            if total <= self.max_bytes:
                break
            if p == keep:
                continue
            shutil.rmtree(p, ignore_errors=True)
            total -= sizes[p]
            log.info("diagnostics: removed old run %s", p.name)

    def flush(self, timeout: float = 5.0):
        """Wait for queued writes (tests, shutdown)."""
        end = time.monotonic() + timeout
        while self.q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.01)

    # ------------------------------------------------------------------ runs
    def _open(self, sid: str, extra: dict) -> _Run:
        run = _Run(self.root, sid, {**self.info, **extra})
        base, k = run.dir, 2
        while run.dir in self._dirs or run.dir.exists():    # e.g. a new run right after a reset
            run.dir = base.with_name(f"{base.name}-{k}")
            k += 1
        self._dirs.add(run.dir)
        self.runs[sid] = run
        self._put(("prune", run.dir))
        log.info("diagnostics: recording scan to %s", run.dir)
        return run

    def _write_summary(self, run: _Run, force: bool = False):
        now = time.monotonic()
        if not force and now - run.last_summary < SUMMARY_SECS:
            return
        run.last_summary = now
        run.summary.update(frames_recorded=run.n, frames_skipped_disk_busy=run.skipped,
                           seconds=round(time.time() - run.t0, 1))
        self._put(("text", run.dir / "summary.json", json.dumps(run.summary, default=_jsonable, indent=1)))

    def close(self, sid: str, outcome: str, **more):
        run = self.runs.pop(sid, None)
        if run is None:
            return
        run.summary.update(outcome=outcome, **more)
        self._write_summary(run, force=True)
        log.info("diagnostics: scan run %s ended: %s (%d frames)", run.dir.name, outcome, run.n)

    # ------------------------------------------------------------------ recording
    def frame(self, sid: str, jpeg: bytes, *, was_scanning: bool, sess, faces: list[dict], vision: dict,
              timings: dict, meta: dict, events: list[dict], stats: dict | None = None,
              settings: dict | None = None):
        """One processed camera frame. `was_scanning`: the session's phase before this frame."""
        if not self.enabled or (not was_scanning and self.mode != "all"):
            if not was_scanning:
                self._idle(sid)
            return
        try:
            run = self.runs.get(sid)
            now = time.monotonic()
            if run is not None and now - run.last_t > GAP_SECS:
                self.close(sid, "abandoned", note=f"no frames for {now - run.last_t:.0f} s")
                run = None
            if run is None and not was_scanning and sess.phase != "solving":
                return                      # already solved (or just lost): nothing to follow
            if run is None:
                cfg = getattr(getattr(sess, "scan", None), "cfg", None)
                run = self._open(sid, {"kind": "scan" if was_scanning else "solve", "scan_config": asdict(cfg) if cfg is not None else None,
                                       "scheme": getattr(sess, "scheme", None), "settings": settings,
                                       "phone": {k: meta.get(k) for k in ("app", "quality", "w", "h", "send_fps")}
                                       if meta else None})
            run.last_t = now
            run.n += 1
            name = f"frames/{run.n:06d}.jpg"
            rec = {"i": run.n, "t": round(time.time() - run.t0, 3), "wall": time.time(), "file": name,
                   "bytes": len(jpeg), "phase_before": "scanning" if was_scanning else sess.phase,
                   "phase_after": sess.phase, "meta": meta or None,
                   "ms": {k: (round(v, 1) if isinstance(v, (int, float)) else v) for k, v in timings.items()},
                   "vision": vision, "faces": faces,
                   "display_state": _display_state(sess),
                   "scan": scan_debug(sess) if was_scanning else None,
                   "track": _track_debug(sess) if not was_scanning else None,
                   "events": [_trim_event(e) for e in events]}
            if stats:
                rec["totals"] = {k: stats.get(k) for k in ("received_total", "processed_total", "dropped_total",
                                                           "received_fps", "processed_fps")}
            if not (self._put(("bytes", run.dir / name, jpeg)) and self._put(("line", run.dir / "frames.jsonl", _dumps(rec)))):
                run.skipped += 1
            sc = rec["scan"] or {}
            run.summary["last_scan"] = {k: sc.get(k) for k in ("seen", "missing", "partial_state", "stable_n", "assembly")}
            run.summary["frames_with_faces"] = run.summary.get("frames_with_faces", 0) + (1 if faces else 0)
            for e in events:
                t = e.get("type")
                if t in ("scan_error", "warning"):
                    run.summary.setdefault("counts", {}).setdefault(t, 0)
                    run.summary["counts"][t] += 1
            if was_scanning and sess.phase != "scanning":
                sol = getattr(sess, "solution", None)
                self._write_summary(run, force=True)
                self.close(sid, "locked", locked_after_s=round(time.time() - run.t0, 1),
                           locked_state_scan_frame=getattr(sess, "scanned_state", None),
                           solving_start_state=getattr(sol, "start_state", None),
                           locked_at_frame=run.n)
            elif not was_scanning and sess.phase != "solving":
                # a solve run ends when track is lost (back to scanning) or the cube is solved
                self._write_summary(run, force=True)
                self.close(sid, "solved" if sess.phase == "solved" else "lost", after_s=round(time.time() - run.t0, 1))
            else:
                self._write_summary(run)
        except Exception:
            log.exception("diagnostics: recording a frame failed")

    def _idle(self, sid: str):
        """A non-scanning frame arrived: an open scan run can't continue (e.g. state loaded by hand)."""
        if sid in self.runs and self.mode != "all":
            self.close(sid, "ended", note="session left scanning without a camera lock")

    def event(self, sid: str, events: list[dict]):
        """Session events from outside the frame path, added to the open run (if any)."""
        run = self.runs.get(sid)
        if run is None or not self.enabled:
            return
        try:
            for e in events:
                t = e.get("type")
                if t in ("scan_progress", "scan_error"):
                    continue        # already in frames.jsonl, once per frame
                if t in ("speech", "voice", "transcript", "stop_audio"):
                    if t != "speech":
                        continue
                    e = {"type": "speech", "text": e.get("text"), "kind": e.get("kind")}
                self._put(("line", run.dir / "events.jsonl",
                           _dumps({"t": round(time.time() - run.t0, 3), **_trim_event(e)})))
                if t in ("reset", "lost"):
                    run.summary.setdefault("counts", {}).setdefault(t, 0)
                    run.summary["counts"][t] += 1
                if t == "reset":
                    # the session started over: this attempt is finished, the next scanning
                    # frame opens a new run directory (later events here belong to that one)
                    self.close(sid, "reset", reset_after_s=round(time.time() - run.t0, 1))
                    break
        except Exception:
            log.exception("diagnostics: recording an event failed")

    # ------------------------------------------------------------------ microphone
    @property
    def audio_enabled(self) -> bool:
        return self.enabled and (env("CUBEVISION_DIAG_AUDIO") or "on").lower() not in ("off", "0", "no", "false")

    def _mic_summary(self, sid: str, m: _MicRun, force: bool = False, **more):
        now = time.monotonic()
        if not force and now - m.last_summary < SUMMARY_SECS:
            return
        m.last_summary = now
        d = {"kind": "mic", "session": sid, "started": m.t0,
             "started_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(m.t0)),
             "seconds": round(m.last - m.mono0, 1), "audio_seconds": round(m.samples / MIC_RATE, 1),
             "side": m.side, "provider": m.provider, "counts": m.counts,
             "outcome": "in_progress", **more}
        self._put(("text", m.dir / "summary.json", json.dumps(d, indent=1)))

    def mic(self, sid: str, pcm: bytes, side: str, provider: str | None) -> None:
        """A chunk of mic audio on its way to speech-to-text (PCM16 mono 16 kHz)."""
        if not self.audio_enabled or not pcm:
            return
        try:
            m = self.mics.get(sid)
            now = time.monotonic()
            if m is not None and (now - m.last > MIC_GAP_SECS or now - m.mono0 > MIC_MAX_SECS):
                self.mic_close(sid, "gap" if now - m.last > MIC_GAP_SECS else "rotated")
                m = None
            if m is None:
                m = self.mics[sid] = _MicRun(self.root, sid)
                self._put(("prune", m.dir))
                log.info("diagnostics: recording mic audio to %s", m.dir)
            if (side, provider) != (m.side, m.provider):
                m.side, m.provider = side, provider
                self._put(("line", m.dir / "mic.jsonl", _dumps({"t": m.now(), "type": "source", "side": side,
                                                                 "provider": provider,
                                                                 "audio_s": round(m.samples / MIC_RATE, 3)})))
            t = m.now()
            if t - m.last_mark >= 1.0:          # where wall time falls in the audio (gaps = mic dropouts)
                m.last_mark = t
                self._put(("line", m.dir / "mic.jsonl", _dumps({"t": t, "type": "mark",
                                                                 "audio_s": round(m.samples / MIC_RATE, 3)})))
            self._put(("wav", m.dir / "mic.wav", bytes(pcm)))
            m.samples += len(pcm) // 2
            m.last = now
            self._mic_summary(sid, m)
        except Exception:
            log.exception("diagnostics: recording mic audio failed")

    def mic_note(self, sid: str, kind: str, **fields) -> None:
        """Something to place on the mic timeline (a transcript, a coach line starting, ...)."""
        m = self.mics.get(sid)
        if m is None or not self.audio_enabled:
            return
        try:
            m.counts[kind] = m.counts.get(kind, 0) + 1
            self._put(("line", m.dir / "mic.jsonl", _dumps({"t": m.now(), "type": kind,
                                                             "audio_s": round(m.samples / MIC_RATE, 3), **fields})))
        except Exception:
            log.exception("diagnostics: mic note failed")

    def mic_events(self, sid: str, events: list[dict]) -> None:
        """Session events that matter for the voice loop."""
        if sid not in self.mics:
            return
        for e in events:
            t = e.get("type")
            if t == "speech":
                self.mic_note(sid, "coach_line", id=e.get("id"), text=e.get("text"), line=e.get("kind"),
                              interrupt=bool(e.get("interrupt")))
            elif t == "stop_audio":
                self.mic_note(sid, "stop_audio", reason=e.get("reason"))
            elif t == "voice":
                self.mic_note(sid, "voice", state=e.get("state"))
            elif t == "transcript" and e.get("final"):
                self.mic_note(sid, "accepted", text=e.get("text"))

    def mic_close(self, sid: str, outcome: str) -> None:
        m = self.mics.pop(sid, None)
        if m is not None:
            self._mic_summary(sid, m, force=True, outcome=outcome)
            log.info("diagnostics: mic run %s ended: %s (%.0f s of audio)", m.dir.name, outcome, m.samples / MIC_RATE)

    def latest(self, n: int = 10) -> list[dict]:
        """Newest runs first, with their summaries (GET /api/diag)."""
        out = []
        try:
            dirs = sorted((p for p in self.root.iterdir() if p.is_dir()), reverse=True)[:n]
        except FileNotFoundError:
            return out
        for p in dirs:
            try:
                s = json.loads((p / "summary.json").read_text())
            except Exception:
                s = {}
            s.pop("scan_config", None)
            out.append({"run": p.name, "path": str(p), **s})
        return out
