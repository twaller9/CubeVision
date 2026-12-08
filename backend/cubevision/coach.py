"""The coach: the conversational and pacing layer over tracker.Session.

It turns tracker events into spoken lines (one move at a time), runs a per-session speech
queue (TTS -> `speech` events, paced by the client's speech_started / speech_ended acks
with a timeout fallback), handles the user's voice (barge-in, echo rejection, quick
commands, questions answered by the LLM), recovery prompts, and the post-solve breakdown.

Nothing here talks to the network directly: TTS, LLM and the clock are injected, so the
whole flow runs in unit tests with fakes. Timers are not tasks: `tick()` checks them and is
called periodically by the server (or explicitly by tests).
"""
from __future__ import annotations

import asyncio
import base64
import logging
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from . import phrasing
from .conversation import store as conversation
from .eleven import estimate_seconds
from .llm import tool
from .tracker import Session

log = logging.getLogger("cubevision.coach")

SCAN_STUCK_S = 8.0        # no new stickers for this long while the camera runs -> help
NO_CUBE_S = 8.0           # solving, camera on but no cube seen -> prompt
NAG_EVERY_S = 20.0        # never repeat a help / no-cube prompt more often than this
IDLE_RESAY_S = 12.0       # same move this long -> say it again (once)
ECHO_WINDOW_S = 3.0       # coach lines that ended this recently can still be echoing (laptop speakers
                          # heard by the glasses mic arrive late and garbled)
ECHO_OVERLAP = 0.7        # share of transcript words close to (edit distance <= 1) a coach word -> echo
HEARING_TIMEOUT_S = 4.0
CAMERA_ACTIVE_S = 3.0
CAMERA_NAGS = 2           # "lost the camera picture" prompts per camera outage
FRAMING_WINDOW_S = 3.0    # the cube is "cut off" when, over this long,
FRAMING_SHARE = 0.4       # ...at least this share of camera frames had it at (or gone past) a frame edge
FRAMING_MIN_FRAMES = 8
FRAMING_EVERY_S = 15.0    # never say the framing hint more often than this
RECOVERY_SHORT_S = 60.0   # the same kind of recovery line again within this long -> the short form
EXPLAIN_EVERY_S = 180.0   # remind what "clockwise" means at most this often (and on the first move)

# ------------------------------------------------------------------ what the coach says
# Every kind of line that can come up more than once has a pool; Variety picks from it
# without saying the same one twice in a row. "_SHORT" pools are for a repeat within a minute.
FRAMING_LINES = {
    "bottom": ("Hold the cube a little higher, so I can see all of it.",
               "Raise the cube a bit, it's slipping out of view.",
               "A little higher, please. I can only see part of the cube.",
               "Lift the cube a touch, so it's fully in view."),
    "top": ("Hold the cube a little lower, so I can see all of it.",
            "Lower the cube a bit, it's slipping out of view.",
            "A little lower, please. I can only see part of the cube.",
            "Bring the cube down a touch, so it's fully in view."),
    "left": ("Move the cube a little to your right, so I can see all of it.",
             "Bring the cube a bit to your right, it's at the edge of my view.",
             "A little to your right, please. The cube is half out of view.",
             "Slide the cube a touch to your right, so it's fully in view."),
    "right": ("Move the cube a little to your left, so I can see all of it.",
              "Bring the cube a bit to your left, it's at the edge of my view.",
              "A little to your left, please. The cube is half out of view.",
              "Slide the cube a touch to your left, so it's fully in view."),
}
INTRO = ("Hi! Hold your cube up in front of you and slowly turn it around, so I can see every side.",
         "Hi there! Slowly turn your cube around in front of you, so I can see every side.",
         "Hello! Let's read your cube first. Hold it up and slowly turn it, so I can see every side.",
         "Hi! Show me your cube: hold it up and slowly turn it until I've seen every side.")
RESET = ("Okay, let's start over. Hold your cube up in front of you and slowly turn it around, "
         "so I can see every side.",
         "Starting fresh! Slowly turn your cube around in front of you, so I can see every side.",
         "Okay, a brand new start. Hold the cube up and turn it slowly, so I can read every side.",
         "Sure, let's begin again. Slowly turn the cube around so I can see all six sides.")
SCAN_MISSING = ("Just need the {c} side.", "Only the {c} side left.", "Now just show me the {c} side.",
                "Last one: the {c} side.")
SCAN_HALF = ("Halfway there, keep turning.", "That's about half. Keep going!", "Good, halfway. Keep turning slowly.",
             "Half the cube read. Keep it coming.")
SCAN_AMBIGUOUS = ("Hold the cube so I can see two sides at once, with a corner pointing at you.",
                  "Try pointing a corner at me, so I see two or three sides at once.",
                  "Could you tilt it so a corner points at me? Then I can see how the sides fit together.",
                  "Show me a corner, with two sides in view at the same time.")
SCAN_ERROR = ("Hmm, something doesn't add up. Let's look again: slowly turn the cube around once more.",
              "I think I misread a colour. Could you turn the cube around slowly once more?",
              "Something looks off. One more slow turn around, please.",
              "Let me double-check. Slowly show me every side again.")
SCAN_HELP_NONE = ("I can't see the cube yet. Hold it about a forearm's length in front of you, "
                  "with one side facing you.",
                  "I don't see the cube yet. Try holding it a forearm's length in front of you.",
                  "Still looking for the cube. Hold it in front of you, about a forearm away.",
                  "No cube in view yet. Bring it in front of you, about a forearm's length away.")
SCAN_HELP_MISSING = ("Try tilting the cube so I can see the {c} side straight on for a second.",
                     "Can you show me the {c} side for a moment?",
                     "I still need the {c} side. Turn it to face you for a second.",
                     "Hold the {c} side toward me for a second, please.")
SCAN_HELP_ALMOST = ("Almost there. Hold each side up to me for a moment longer, one at a time.",
                    "Nearly done. Show me each side for a second, one at a time.",
                    "So close. Hold each side still for a moment, one by one.",
                    "Almost got it. Go a little slower, one side at a time.")
READ_DONE = ("Got it, I've read the whole cube!", "Great, I've got the whole cube!",
             "All six sides read. Let's solve it!", "Got it! I know where every piece is now.")
NAMING = ("I'll call each side by the colour of its centre piece, so hold it however you like.",
          "I'll name each side by its centre colour, so you can hold it any way you like.",
          "Hold it however feels comfortable: I'll name each side by its centre colour.",
          "No need to hold it a special way. I'll name each side by the colour in its middle.")
RESUME = ("Got it! Let's carry on from here.", "Great, I can see it again. Let's keep going.",
          "There we go, I've got it again. On we go.", "Okay, all read again. Let's continue.")
RESUME_SHORT = ("Okay, got it again.", "Back on track.", "Got it.", "All good, carrying on.")
REPLAN = ("No worries, I've found a new way from here.", "Okay, I've worked out a new route from here.",
          "No problem, I've got a new plan from here.", "Alright, new plan from this point.")
REPLAN_SHORT = ("New plan.", "Okay, new route.", "Fine, a new way from here.", "Got a new plan.")
LEVEL = ("Okay, I've changed how we'll do the last layer.", "Sure, switching how we do the last layer.",
         "Okay, the last layer will be done the other way now.", "Got it, new last-layer method.")
LOST = ("I lost track of the cube there. Slowly turn it around so I can see every side again.",
        "Hmm, I can't follow the cube any more. Give me a slow look at every side and we'll carry on.",
        "Lost my place there, no problem. Slowly show me every side again.",
        "That moved a bit too much for me to follow. Turn it around slowly so I can read it again.")
LOST_SHORT = ("Lost it again, one more slow look, please.", "Once more, slowly around.",
              "Let me read it again. Slowly, please.", "One more look at every side, please.")
RESCAN = ("Okay, let's take another look. Slowly turn the cube around so I can see every side.",
          "Sure, I'll read it again. Slowly show me every side.",
          "Okay, reading the cube again. Turn it around slowly.",
          "Let's have a fresh look. Slowly turn it so I see every side.")
RESCAN_SHORT = ("Okay, one more look.", "Sure, show me again.", "Reading it again.", "Okay, again, slowly.")
UNDO = ("Oops, that wasn't quite the move I meant. No problem, let's undo it.",
        "Not quite that one. Let's undo it.",
        "Oh, that was a different turn. Let's undo it.",
        "Whoops, different move. No problem, we'll undo it.")
UNDO_SHORT = ("Let's undo that.", "Undo that one.", "Not that one, let's undo it.", "Let's undo that one too.")
EXTRA = ("Oops, that's a few extra turns.", "A few extra turns there, no problem.",
         "Some extra turns, that's okay.", "That's a few more turns than I asked, no worries.")
EXTRA_SHORT = ("Extra turns again, that's fine.", "No problem.", "Okay, a few more turns.", "That's fine.")
STILL_ON = ("We're still on {n}.", "Still working on {n}.", "Back to {n}.", "Carrying on with {n}.")
SOLVED = ("You did it! The cube is solved. Amazing work!", "Solved! You did it. Fantastic!",
          "That's it, the cube is solved! Brilliant work.", "You solved it! Amazing job.")
NO_CUBE = ("I can't see the cube right now. Hold it up in front of you.",
           "I've lost sight of the cube. Bring it back in front of you.",
           "Where did the cube go? Hold it in front of you so I can see it.",
           "The cube is out of view. Hold it up where I can see it.")
NO_CAMERA = ("I've lost the camera picture. Is the camera still on?",
             "The camera picture stopped. Is the camera still running?",
             "I'm not getting any picture from the camera. Can you check it?",
             "No camera picture right now. Is it still on?")
TAKE_TIME = ("Take your time.", "No rush.", "Whenever you're ready.", "Still here when you need me.")
READY = ("When you're ready: ", "Back to it: ", "Okay, next: ", "So, next: ")
NOTHING_SCANNING = ("Let's finish reading the cube first. Keep turning it slowly so I can see every side.",
                    "I'm still reading the cube. Keep turning it slowly.",
                    "Not yet, I still need to see every side. Keep turning it.",
                    "First I need to finish reading it. Keep turning it slowly.")
NOTHING_SOLVED = ("The cube is already solved!", "It's already solved! Nice.", "Nothing left to do, it's solved!",
                  "All done, the cube is solved.")
NOTHING_WAIT = ("Hang on.", "One moment.", "Just a second.", "Hold on a moment.")
NO_LLM = ("Sorry, I can't answer questions right now, but you can say next, repeat, or go back.",
          "I can't answer questions at the moment. You can still say next, repeat, or go back.",
          "Questions aren't working right now, sorry. Next, repeat, and go back still work.",
          "Sorry, no answers right now. But next, repeat, and go back work fine.")
NOT_CAUGHT = ("Sorry, I didn't catch that. Could you say it again?", "Sorry, could you say that again?",
              "I missed that, sorry. One more time?", "Hmm, I didn't get that. Could you repeat it?")


class Variety:
    """Deterministic, no-repeat choice per kind of line: a seeded shuffle bag per key, so
    every variant comes up before any repeats and the same one is never said twice in a row."""

    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.bags: dict[str, list[int]] = {}
        self.last: dict[str, int] = {}

    def pick(self, key: str, n: int) -> int:
        if n <= 1:
            return 0
        bag = [i for i in self.bags.get(key, []) if i < n]
        if not bag:
            bag = list(range(n))
            self.rng.shuffle(bag)
            if bag[-1] == self.last.get(key):        # pop() takes from the end
                bag[0], bag[-1] = bag[-1], bag[0]
        i = bag.pop()
        self.bags[key], self.last[key] = bag, i
        return i

    def choose(self, key: str, pool) -> str:
        return pool[self.pick(key, len(pool))]


SYSTEM_PROMPT = """\
You are Erno, a warm, upbeat Rubik's cube coach. You talk to a beginner through smart \
glasses while they hold a real cube; everything you write is read aloud.

Rules:
- Answer in one to three short spoken sentences. Plain words only: no markdown, lists, emoji or symbols.
- Never use cube notation (like R, U', F2) or jargon (OLL, PLL, F2L, AUF, CFOP).
- Never tell the user how to hold the cube (no "yellow on top", "green facing you"): they hold it \
any way they like. Name a side by the colour of its centre piece ("the side with the blue centre", \
"the blue side") and say a turn is clockwise or counter-clockwise as if looking straight at that \
side, or a half turn, the way the coach does: "turn the side with the blue centre clockwise". Never \
use front, back, left, right, top, bottom, up or down for sides, layers or turn directions.
- Use the live session below to answer questions about what they just did, what's next and why.
- Answer "why did I just..." questions from the move log: say what that move was working towards. \
Never say a move was wrong, a mistake, or not what you asked for unless the move log marks that \
move as A MISTAKE. Moves marked ASKED FOR were correct.
- The speech is transcribed automatically and may have small errors; go with the likely meaning.
- The coach's move instructions are spoken automatically; don't list upcoming moves unless asked.
- Use a tool when the user wants an action: next (they did the current move), back (go back one move), \
repeat (say the current move again), rescan (they dropped or scrambled the cube, or want it read \
again), reset (start completely over). When you call a tool, a short spoken sentence is optional.
- If you don't know, say so briefly."""

TOOLS = [
    tool("next", "The user has done the current move and wants the next one."),
    tool("back", "Go back one move: the user wants to redo the previous move."),
    tool("repeat", "Say the current move instruction again."),
    tool("rescan", "The cube got dropped or scrambled, or the user wants it read again: scan it again "
                   "and continue the solve from wherever it is."),
    tool("reset", "Start completely over with a new scramble (forget the current solve)."),
]

_FILLERS = {"um", "uh", "hmm", "mm", "ah", "oh", "er", "erm", "uhm", "mhm", "huh"}
_INTENTS = [
    ("next", re.compile(r"^(?:(?:ok(?:ay)?|alright|all right|yes|yeah|yep|good|cool)\s*)*"
                        r"(?:next|next one|next move|done|did it|i did it|i'?m done|got it|finished|ready|go on)"
                        r"(?:\s*(?:please|one|move))*$")),
    ("repeat", re.compile(r"^(?:repeat(?: that)?(?: please)?|say (?:that|it) again(?: please)?|again|"
                          r"what was that|come again|pardon|sorry what|one more time|what)$")),
    ("back", re.compile(r"^(?:go back(?: one)?|back|previous(?: move)?|undo(?: that)?)(?: please)?$")),
    ("reset", re.compile(r"^(?:start over|reset|restart|start again)(?: please)?$")),
    ("rescan", re.compile(r"^(?:i dropped it|i dropped the cube|rescan|scan (?:it |the cube )?again)$")),
]


_CLAUSE = re.compile(r"[,;:]\s+")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def _edit1(a: str, b: str) -> bool:
    """Edit distance between a and b is at most 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] if la == lb else a[i:] == b[i + 1:]


def _near(w: str, ref: set[str]) -> bool:
    return w in ref or any(_edit1(w, r) for r in ref)


def is_noise(text: str) -> bool:
    w = words(text)
    return not w or len(re.sub(r"[^a-z0-9]", "", text.lower())) <= 2 or all(x in _FILLERS for x in w)


def quick_intent(text: str) -> str | None:
    t = " ".join(words(text))
    for name, rx in _INTENTS:
        if rx.match(t):
            return name
    return None


class Clock:
    """Real time. Tests inject a fake with the same two methods."""

    def now(self) -> float:
        return time.monotonic()

    async def wait(self, event: asyncio.Event, timeout: float) -> bool:
        try:
            await asyncio.wait_for(event.wait(), max(0.0, timeout))
            return True
        except asyncio.TimeoutError:
            return False


@dataclass
class Line:
    text: str
    kind: str = "coach"           # coach | answer | celebrate | nudge
    group: str = ""               # "instruction" lines supersede each other
    interrupt: bool = False
    tts: asyncio.Future | None = None
    cancelled: bool = False       # superseded while its audio was being synthesised (SM-3)


@dataclass
class Playing:
    id: int
    line: Line
    est: float
    deadline: float
    started: float | None = None
    done: bool = False
    wake: asyncio.Event = field(default_factory=asyncio.Event)


Send = Callable[[list[dict]], Awaitable[None]]


class Coach:
    def __init__(self, sid: str, session: Session, send: Send, *, tts=None, llm=None, clock=None,
                 vision_enabled: bool = False):
        self.sid, self.session, self.send = sid, session, send
        self.tts, self.llm = tts, llm
        self.clock = clock or Clock()
        self.session.clock = self.clock.now
        self.vision_enabled = vision_enabled
        self.active = True               # False while the session is not started: say nothing, nudge nothing
        self.queue: list[Line] = []
        self.pending: Line | None = None     # popped by the worker, TTS in progress (SM-2/3)
        self.playing: Playing | None = None
        self.speech_id = 0
        self.gen = 0
        self.voice_state = "idle"
        self.caption = ""
        self.hearing_since: float | None = None
        self.thinking = False
        self.spoken: deque[tuple[str, float]] = deque(maxlen=8)
        self.answer_task: asyncio.Task | None = None
        self.summary_task: asyncio.Task | None = None
        self.on_reset: Callable[[], None] | None = None   # server: clear vision calibration (SM-19)
        self._stop_sent_t = -1e9         # last stop_audio sent (SM-8: once per finished line)
        self._plan_ref = None            # current plan object and a counter for move_key (no id() reuse)
        self._plan_no = 0
        self._camera_nags = 0            # "lost the camera picture" prompts since the last frame
        self._framing: deque = deque(maxlen=150)   # (time, edge) per camera frame, see note_framing
        self.tasks: set[asyncio.Task] = set()
        self._loop = None
        self._worker: asyncio.Task | None = None
        self._qev: asyncio.Event | None = None
        # timers / rate limits
        self.said_at: dict[str, float] = {}
        self.last_frame_t: float | None = None
        self.last_obs_t: float | None = None
        self.stickers_seen = 0
        self.stickers_changed_t = self.clock.now()
        self.move_key = None
        self.move_key_t = self.clock.now()
        self.resaid_key = None
        self.scan_said: set[str] = set()
        self.created_t = self.clock.now()
        # what was said, to vary it and keep repeats short
        self.variety = Variety()
        self._recovered: dict[str, float] = {}   # kind of recovery line -> when it was last said
        self._explained_t: float | None = None   # last time "clockwise" was explained this solve
        self._last_move: tuple | None = None     # (plan, (move_index, kind, undo, move)) last spoken move
        self._undo_fresh = False                 # next undo move is the first after an off_track
        self._step_said: tuple | None = None     # (stage, slot) of the step last introduced
        self._short_t = -1e9                     # last short recovery line

    # ================================================================== tracker events
    async def handle(self, events: list[dict]) -> list[dict]:
        """Send tracker events to the clients and speak about them. Returns the events."""
        if not events:
            return events
        lines = self._lines_for(events)
        await self.send(events)
        for ln in lines:
            self.enqueue(ln)
        return events

    def note_framing(self, edge: str | None) -> None:
        """Per camera frame, from vision: the frame edge the cube is cut off at ("bottom", "top",
        "left", "right"), "" when it is fully in view, None when no cube was found. A frame with
        no cube right after frames where it sat on an edge counts as cut off at that edge (it
        slid out of the picture)."""
        now = self.clock.now()
        if edge is None:
            last = self._framing[-1] if self._framing else None
            edge = last[1] if last and last[1] and now - last[0] < 1.5 else None
            if edge is None:
                self._framing.append((now, ""))
                return
        self._framing.append((now, edge))

    def framing_hint(self) -> str | None:
        """The edge to talk about now, or None."""
        now = self.clock.now()
        while self._framing and now - self._framing[0][0] > FRAMING_WINDOW_S:
            self._framing.popleft()
        if len(self._framing) < FRAMING_MIN_FRAMES:
            return None
        counts: dict[str, int] = {}
        for _, e in self._framing:
            if e:
                counts[e] = counts.get(e, 0) + 1
        if not counts:
            return None
        edge = max(counts, key=lambda k: counts[k])
        return edge if counts[edge] >= FRAMING_SHARE * len(self._framing) else None

    async def frame(self, observations) -> list[dict]:
        now = self.clock.now()
        self.last_frame_t = now
        self._camera_nags = 0
        if observations:
            self.last_obs_t = now
        if self.session.phase == "scanning" and "intro" not in self.said_at:
            self.enqueue(Line(self._intro_text()))
            self.said_at["intro"] = now
        return await self.handle(self.session.on_frame(observations))

    def _intro_text(self) -> str:
        return self.variety.choose("intro", INTRO)

    def intro(self, force: bool = False) -> None:
        """Opening scan line (device connected, reset, simulator scan)."""
        now = self.clock.now()
        if self.session.phase != "scanning":
            return
        if not force and now - self.said_at.get("intro", -1e9) < 30:
            return
        self.said_at["intro"] = now
        self.enqueue(Line(self._intro_text()))

    def resay_current(self) -> None:
        """A device (re)connected mid-solve: the line in flight went to the old socket, so say
        the current move again now instead of waiting for the idle resay."""
        s = self.session
        now = self.clock.now()
        nm = s.next_move()
        if s.phase != "solving" or not nm or now - self.said_at.get("reconnect", -1e9) < 3:
            return
        self.said_at["reconnect"] = now
        self.move_key_t = now
        self.enqueue(Line(self.full_move_text(), group="instruction"))

    # ------------------------------------------------------------------ wording helpers
    def _pick(self, key: str, pool, **fmt) -> str:
        text = self.variety.choose(key, pool)
        return text.format(**fmt) if fmt else text

    def _recovery(self, kind: str, full, short) -> str:
        """A recovery line; the short form when the same kind came up within a minute."""
        now = self.clock.now()
        recent = now - self._recovered.get(kind, -1e9) < RECOVERY_SHORT_S
        self._recovered[kind] = now
        if recent:
            self._short_t = now
        return self._pick(kind + (":short" if recent else ""), short if recent else full)

    def _step_start(self, pos: int) -> int:
        """Plan index where the step containing plan move `pos` starts."""
        start = 0
        for end in getattr(self.session, "step_ends", None) or []:
            if pos < end:
                return start
            start = end
        return start

    def plan_move_text(self, pos: int, explain: bool = False) -> str:
        """The instruction for plan move `pos` as the coach says it: the full form for the first
        move of a step, then short forms that rotate so two moves in a row never sound the same."""
        s = self.session
        flat = s.flat
        if pos >= len(flat):
            return ""
        k = pos - self._step_start(pos)
        return phrasing.say_move(flat[pos], s.colours, first=k == 0, form=k - 1, explain=explain)

    def full_move_text(self, explain: bool = False) -> str:
        """The current move (plan or undo) in the clearest form."""
        nm = self.session.next_move()
        return phrasing.say_move(nm[0], self.session.colours, True, explain=explain) if nm else ""

    def _should_explain(self, move: str, step_first: bool) -> bool:
        """Say what clockwise means on the first quarter turn of a solve, then now and then."""
        if move.endswith("2"):
            return False
        t = self._explained_t
        return t is None or (step_first and self.clock.now() - t > EXPLAIN_EVERY_S)

    def _move_line(self, ev: dict) -> str:
        s = self.session
        move, kind, pos = ev["move"], ev.get("kind", "plan"), ev.get("move_index", s.pos)
        key = (pos, kind, tuple(s.undo), move)
        last = self._last_move
        repeat = last is not None and last[0] is s.solution and last[1] == key
        self._last_move = (s.solution, key)
        if kind == "undo":
            first = self._undo_fresh or repeat
            self._undo_fresh = False
            return phrasing.say_move(move, s.colours, first, form=len(s.undo))
        step_first = pos == self._step_start(pos)
        explain = self._should_explain(move, step_first or repeat)
        if explain:
            self._explained_t = self.clock.now()
        if repeat or explain:
            return phrasing.say_move(move, s.colours, True, explain=explain)
        if pos < len(s.flat) and s.flat[pos] == move:
            return self.plan_move_text(pos)
        return ev.get("say") or phrasing.say_move(move, s.colours, True)

    def _lines_for(self, events: list[dict]) -> list[Line]:
        s = self.session
        cols = s.colours
        out: list[Line] = []
        now = self.clock.now()
        for ev in events:
            t = ev.get("type")
            if t in ("reset", "lost"):
                # whatever was being answered or summarised is about the old cube (SM-6, SM-7)
                self._cancel_answer()
                self._cancel_task("summary_task")
            if t == "reset":
                self.scan_said.clear()
                self.said_at.pop("intro", None)
                self.stickers_seen, self.stickers_changed_t = 0, now
                self.said_at["intro"] = now
                self._recovered.clear()
                self._explained_t, self._step_said = None, None
                out.append(Line(self._pick("reset", RESET), interrupt=True))
            elif t == "scan_progress":
                out += self._scan_progress_lines(ev)
            elif t == "scan_error":
                key = "ambiguous" if ev.get("ambiguous") else "scan_error"
                if now - self.said_at.get(key, -1e9) > 10:
                    self.said_at[key] = now
                    pool = SCAN_AMBIGUOUS if ev.get("ambiguous") else SCAN_ERROR
                    out.append(Line(self._pick(key, pool), kind="nudge"))
            elif t == "solution":
                # the cube is read: scan chatter still waiting to be spoken ("halfway there",
                # "show me the green side") is stale now, so drop it instead of saying it late
                self.queue = [q for q in self.queue if q.group != "scan"]
                if self.pending is not None and self.pending.group == "scan":
                    self.pending.cancelled = True
                # never a holding orientation: sides are named by their centre colour
                reason = s.solve_reason
                if reason == "resume":
                    out.append(Line(self._recovery("resume", RESUME, RESUME_SHORT), group="intro"))
                elif reason == "replan":
                    out.append(Line(self._recovery("replan", REPLAN, REPLAN_SHORT), group="intro"))
                elif reason == "level":
                    out.append(Line(self._pick("level", LEVEL), group="intro"))
                else:
                    self._explained_t, self._step_said = None, None
                    out.append(Line(self._pick("read_done", READ_DONE) + " " + self._pick("naming", NAMING),
                                    group="intro"))
            elif t == "step":
                st = s.solution.steps[ev["index"]]
                pair = s.pair_no(ev["index"])
                skey = (phrasing._stage(st), st.slot if st.phase == "f2l" else "")
                if s.solve_reason and skey == self._step_said:
                    # a new plan for the step we were already on: no full introduction again, and
                    # nothing at all right after a short "got it again"
                    if now - self._short_t > 5:
                        out.append(Line(self._pick("still_on", STILL_ON, n=phrasing.step_name(st, cols)),
                                        group="intro"))
                else:
                    out.append(Line(phrasing.step_intro(st, cols, pair, first_pair=pair == 1,
                                                        first=ev["index"] == 0 and not s.solve_reason,
                                                        variant=self.variety.pick("next_pair", 4)),
                                    group="intro"))
                self._step_said = skey
            elif t == "move":
                out.append(Line(self._move_line(ev), group="instruction"))
                self._prefetch_next()
            elif t == "step_done":
                st = s.solution.steps[ev["index"]]
                if not st.moves:
                    out.append(Line(phrasing.skip_line(st, cols, self.variety.pick("skip", 4)), kind="celebrate"))
                else:
                    last_pair = st.phase == "f2l" and not any(
                        x.phase == "f2l" for x in s.solution.steps[ev["index"] + 1:])
                    stage = "last_pair" if last_pair else phrasing._stage(st)
                    text = phrasing.step_done_line(st, cols, s.pair_no(ev["index"]), last_pair,
                                                   variant=self.variety.pick("done:" + stage, 4))
                    if text:
                        out.append(Line(text, kind="celebrate"))
            elif t == "off_track":
                if ev.get("undo"):
                    self._undo_fresh = True
                    out.append(Line(self._recovery("undo", UNDO, UNDO_SHORT), kind="nudge", interrupt=True))
                else:
                    out.append(Line(self._recovery("extra", EXTRA, EXTRA_SHORT), kind="nudge", interrupt=True))
            elif t == "lost":
                self.scan_said.clear()
                self.stickers_seen, self.stickers_changed_t = 0, now
                if ev.get("reason") == "lost":
                    out.append(Line(self._recovery("lost", LOST, LOST_SHORT), kind="nudge", interrupt=True))
                else:
                    out.append(Line(self._recovery("rescan", RESCAN, RESCAN_SHORT), interrupt=True))
            elif t == "solved":
                out.append(Line(self._pick("solved", SOLVED), kind="celebrate"))
                self._cancel_task("summary_task")
                self.summary_task = self._spawn(self._summarize())
        return out

    def _scan_progress_lines(self, ev: dict) -> list[Line]:
        now = self.clock.now()
        known = ev.get("stickers_known", 0)
        if known != self.stickers_seen:
            self.stickers_seen, self.stickers_changed_t = known, now
        if now - self.said_at.get("scan_line", -1e9) < 4:
            return []
        missing = ev.get("missing") or []
        line = None
        if len(missing) == 1 and f"missing{missing[0]}" not in self.scan_said:
            self.scan_said.add(f"missing{missing[0]}")
            line = self._pick("scan_missing", SCAN_MISSING, c=phrasing.colour_name(missing[0]))
        elif known >= 27 and len(missing) > 1 and "half" not in self.scan_said and not self.session.resuming:
            self.scan_said.add("half")
            line = self._pick("scan_half", SCAN_HALF)
        if not line:
            return []
        self.said_at["scan_line"] = now
        return [Line(line, group="scan")]

    def _prefetch_next(self):
        """Synthesise the instruction after this one while the user does this move."""
        s = self.session
        if not self.tts or not hasattr(self.tts, "prefetch") or s.undo or s.phase != "solving":
            return
        nxt = self.plan_move_text(s.pos + 1)
        if nxt:
            self.tts.prefetch(nxt)

    # ================================================================== speech queue
    def enqueue(self, line: Line) -> None:
        if not line.text or not self.active:
            return
        line.text = phrasing.scrub(line.text, self._colours()) if phrasing.has_notation(line.text) else line.text
        pend = self.pending
        if line.interrupt:
            self.queue.clear()
            if pend is not None:
                pend.cancelled = True
            self._end_playing()
        elif line.group == "instruction":
            self.queue = [q for q in self.queue if q.group != "instruction"]
            if pend is not None and pend.group == "instruction":
                pend.cancelled = True     # still being synthesised: never play the stale move
            p = self.playing
            if p and p.line.group == "instruction":
                line.interrupt = True     # the user is ahead of the coach: cut the stale move short
                self._end_playing()
        if self.tts and hasattr(self.tts, "prefetch"):
            self.tts.prefetch(line.text)
        self.queue.append(line)
        self._ensure_worker()
        self._qev.set()

    def _ensure_worker(self):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._loop is not loop or self._worker is None or self._worker.done():
            if self._loop is not loop:
                self.playing = None      # a worker on a finished event loop (test clients) is gone
                self.pending = None
            self._loop = loop
            self._qev = asyncio.Event()
            self._worker = loop.create_task(self._run_queue())

    def _end_playing(self):
        p = self.playing
        if p and not p.done:
            p.done = True
            p.wake.set()

    @property
    def busy(self) -> bool:
        return self.playing is not None or bool(self.queue) or self.pending is not None

    def _recently_spoke(self) -> bool:
        """A line ended (by our pacing) recently enough that a client may still be playing it."""
        return bool(self.spoken) and self.clock.now() - self.spoken[-1][1] < ECHO_WINDOW_S + 5

    async def _run_queue(self):
        while True:
            while not self.queue:
                self._qev.clear()
                await self._qev.wait()
            line = self.queue.pop(0)
            gen = self.gen
            audio = None
            self.pending = line
            try:
                if self.tts:
                    try:
                        audio = await self.tts.synth(line.text, self.sid)
                    except Exception:
                        log.exception("TTS failed")
            finally:
                if self.pending is line:
                    self.pending = None
            if gen != self.gen or line.cancelled:
                continue      # barge-in or superseded while synthesising
            try:
                await self._play(line, audio)
            except Exception:
                log.exception("speech playback failed")
                self.playing = None

    async def _play(self, line: Line, audio: bytes | None):
        self.speech_id += 1
        now = self.clock.now()
        est = self.tts.duration(audio, line.text) if (self.tts and hasattr(self.tts, "duration")) \
            else estimate_seconds(line.text)
        p = self.playing = Playing(self.speech_id, line, est, deadline=now + est + 1.0)
        ev = {"type": "speech", "id": p.id, "text": line.text, "kind": line.kind, "interrupt": line.interrupt,
              "audio_format": getattr(self.tts, "audio_format", "mp3")}
        if audio:
            ev["audio_b64"] = base64.b64encode(audio).decode()
        self.caption = line.text
        await self._voice()
        await self.send([ev])
        while not p.done:
            remaining = p.deadline - self.clock.now()
            if remaining <= 0:
                break
            p.wake.clear()
            await self.clock.wait(p.wake, remaining)
        p.done = True
        self.spoken.append((line.text, self.clock.now()))
        if self.playing is p:
            self.playing = None
        await self._voice()

    async def ack(self, kind: str, speech_id) -> None:
        """speech_started / speech_ended from whichever client plays the audio."""
        p = self.playing
        # the Android relay echoes the id back as a string (SM-1)
        if p is None or speech_id is None or str(p.id) != str(speech_id):
            return
        if kind == "speech_started":
            p.started = self.clock.now()
            p.deadline = p.started + p.est + 1.5
            p.wake.set()
        elif kind == "speech_ended":
            self._end_playing()

    async def stop(self, reason: str = "barge_in") -> None:
        """Stop talking now and forget everything queued."""
        self.gen += 1
        self.queue.clear()
        was = self.playing is not None
        self._end_playing()
        # A client can still be playing a line our pacing already considers over (late start,
        # lost acks): stop it too, once per finished line (SM-8). Clients treat it idempotently.
        recent = self._recently_spoke() and self.spoken[-1][1] > self._stop_sent_t
        if was or recent or reason != "barge_in":
            self._stop_sent_t = self.clock.now()
            await self.send([{"type": "stop_audio", "reason": reason}])

    async def _voice(self):
        if self.hearing_since is not None:
            st = "hearing"
        elif self.playing is not None:
            st = "speaking"
        elif self.thinking:
            st = "thinking"
        else:
            st = "idle"
        if st != self.voice_state:
            self.voice_state = st
            await self.send([{"type": "voice", "state": st}])

    # ================================================================== listening
    def is_echo(self, text: str) -> bool:
        """Is this transcript just the coach's own voice coming back through the mic?"""
        toks = words(text)
        if not toks:
            return True
        ref: set[str] = set()
        now = self.clock.now()
        if self.playing is not None:
            ref |= set(words(self.playing.line.text))
        for t, end in self.spoken:
            if now - end <= ECHO_WINDOW_S:
                ref |= set(words(t))
        if not ref:
            return False
        return sum(1 for w in toks if _near(w, ref)) / len(toks) >= ECHO_OVERLAP

    async def on_partial(self, text: str) -> None:
        if is_noise(text) or self.is_echo(text):
            return
        w = words(text)
        if len(w) < 2 and len(w[0]) < 4:
            return    # one short word: wait for more before interrupting anything
        self.hearing_since = self.clock.now()
        if self.llm is not None and hasattr(self.llm, "warm"):
            self._spawn(self.llm.warm())      # the user is talking: get the connection ready
        self._cancel_answer()                 # the user talks over the answer: drop the rest (SM-4)
        if self.busy or self._recently_spoke():
            await self.stop("barge_in")
        await self.send([{"type": "transcript", "role": "user", "text": text.strip(), "final": False}])
        await self._voice()

    async def on_final(self, text: str) -> None:
        self.hearing_since = None
        text = text.strip()
        if is_noise(text) or self.is_echo(text):
            await self._voice()
            return
        await self.user_said(text)

    async def user_said(self, text: str, typed: bool = False) -> None:
        """A complete user utterance (voice or typed)."""
        text = text.strip()
        if not text:
            return
        self.hearing_since = None
        self._cancel_answer()                  # a newer utterance replaces any answer in flight (SM-5)
        if self.busy or self._recently_spoke():
            await self.stop("barge_in")
        self.move_key_t = self.clock.now()     # talking counts as activity
        await self.send([{"type": "transcript", "role": "user", "text": text, "final": True}])
        intent = quick_intent(text)
        if intent:
            await self._voice()
            await self.command(intent)
            return
        self.answer_task = self._spawn(self._answer(text))

    def _cancel_task(self, attr: str) -> None:
        t = getattr(self, attr)
        setattr(self, attr, None)
        if t is not None and not t.done() and t is not asyncio.current_task():
            t.cancel()

    def _cancel_answer(self) -> None:
        """Drop the LLM answer in flight: its remaining sentences, tool calls and reminder."""
        t = self.answer_task
        if t is not None and not t.done() and t is not asyncio.current_task():
            self._cancel_task("answer_task")
            self.thinking = False

    # ================================================================== commands
    async def command(self, action: str) -> list[dict]:
        s = self.session
        if action == "next":
            ev = s.cmd_next()
            if not ev:
                self.enqueue(Line(self._nothing_to_do()))
        elif action == "back":
            ev = s.cmd_back()
        elif action == "repeat":
            ev = s.cmd_repeat()
            if not ev:
                self.enqueue(Line(self.caption or self._nothing_to_do()))
        elif action == "rescan":
            ev = s.rescan("rescan")
        elif action == "reset":
            self._cancel_answer()
            self._cancel_task("summary_task")
            await self.stop("reset")
            ev = s.reset()
            if self.on_reset is not None:     # e.g. vision colour calibration (SM-19)
                try:
                    self.on_reset()
                except Exception:
                    log.exception("on_reset failed")
        else:
            return []
        return await self.handle(ev)

    def _nothing_to_do(self) -> str:
        if self.session.phase == "scanning":
            return self._pick("nothing_scanning", NOTHING_SCANNING)
        if self.session.phase == "solved":
            return self._pick("nothing_solved", NOTHING_SOLVED)
        return self._pick("nothing_wait", NOTHING_WAIT)

    def _colours(self) -> dict[str, str] | None:
        """Face letter -> centre colour of the current plan, None before the cube is read."""
        s = self.session
        return s.colours if s.solution else None

    # ================================================================== questions
    def describe(self) -> str:
        """The live session in plain words, for the LLM."""
        s = self.session
        snap = s.snapshot()
        if s.phase == "scanning":
            seen = ", ".join(phrasing.colour_name(c) for c in snap["faces_seen"]) or "none"
            missing = ", ".join(phrasing.colour_name(c) for c in snap["missing"]) or "none"
            lead = ("The user lost track mid-solve (dropped or scrambled the cube); we're reading it again "
                    "and will continue the solve. " if s.resuming else "")
            return (f"{lead}Phase: reading the cube. The user turns it around in front of the glasses. "
                    f"Sides seen: {seen}. Still needed: {missing}. Stickers read: {snap['stickers_known']} of 54.")
        cols = s.colours
        lines = [phrasing.colour_rules(cols)]
        if s.phase == "solved":
            bd = s.stats.breakdown or {}
            lines.append(f"The cube is SOLVED. Time {bd.get('total_seconds')} seconds, "
                         f"{bd.get('total_moves')} moves, {bd.get('mistakes')} mistakes.")
            return "\n".join(lines + self.move_log())
        steps = s.solution.steps
        i = min(s.cur_step, len(steps) - 1)
        st = steps[i]
        start = s.step_ends[i - 1] if i else 0
        lines.append(f"Current step {i + 1} of {len(steps)}: {s.title(i)}. {phrasing.step_why(st, cols)}")
        lines.append(f"Moves done in this step: {s.pos - start} of {len(st.moves)}.")
        lines += self.move_log()
        nm = s.next_move()
        if nm:
            if nm[1] == "undo":
                lines.append(f"The user made a wrong turn and is undoing it. Next: {self.full_move_text()}")
            else:
                lines.append(f"Next move: {self.full_move_text()}")
        lines.append(f"Mistakes so far: {s.stats.mistakes}.")
        rest = [s.title(k) for k in range(i + 1, len(steps)) if steps[k].moves]
        if rest:
            lines.append("Steps after this: " + "; ".join(rest) + ".")
        return "\n".join(lines)

    def move_log(self, n: int = 8) -> list[str]:
        """The user's last moves in words, each tagged asked-for / mistake / undo."""
        log_ = self.session.history[-n:]
        cols = self._colours()
        if not log_:
            return ["Move log: no moves yet."]
        tag = {"plan": "ASKED FOR", "wrong": "A MISTAKE (not the move I asked for)",
               "undo": "AN UNDO (taking back an earlier mistake)"}
        out = [f"Move log, the user's last {len(log_)} moves, oldest first (the last line is the move they "
               f"just did):"]
        for k, h in enumerate(log_, 1):
            line = f"{k}. turned {phrasing.short_move(h['move'], cols)}: {tag.get(h['kind'], h['kind'])}"
            if h.get("purpose"):
                line += f"; {h['purpose']}"
            out.append(line)
        last = log_[-1]
        if last["kind"] == "plan":
            out.append("The last move was exactly the move I asked for, done correctly.")
        return out

    def _history_messages(self) -> list[dict]:
        msgs: list[dict] = []
        for rec in conversation.history(self.sid, 14):
            role = "user" if rec["role"] == "user" else "assistant"
            if msgs and msgs[-1]["role"] == role:
                msgs[-1]["content"] += "\n" + rec["text"]
            else:
                msgs.append({"role": role, "content": rec["text"]})
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
        return msgs

    async def _answer(self, text: str) -> None:
        s = self.session
        self.thinking = True
        await self._voice()
        acted = False
        said: list[str] = []
        try:
            if not self.llm:
                said.append(self._pick("no_llm", NO_LLM))
                self.enqueue(Line(said[-1], kind="answer"))
            else:
                msgs = self._history_messages()
                if not msgs or msgs[-1]["role"] != "user" or text not in msgs[-1]["content"]:
                    msgs.append({"role": "user", "content": text})
                instructions = f"{SYSTEM_PROMPT}\n\nLive session:\n{self.describe()}"
                buf = ""
                tools: list[str] = []
                async for item in self.llm.stream(instructions, msgs, TOOLS):
                    if item[0] == "text":
                        buf += item[1]
                        while True:
                            m = re.search(r"[.!?](?:\s+)", buf)
                            if (not m or m.end() < 12) and not said:
                                # first chunk: don't wait for a long sentence to end, a clause will do
                                m = _CLAUSE.search(buf, 45)
                            if not m or m.end() < 12:
                                break
                            sent, buf = buf[:m.end()].strip(), buf[m.end():]
                            said.append(phrasing.scrub(sent, self._colours()))
                            self.enqueue(Line(said[-1], kind="answer", group="answer"))
                    elif item[0] == "tool":
                        tools.append(item[1])
                if buf.strip():
                    said.append(phrasing.scrub(buf.strip(), self._colours()))
                    self.enqueue(Line(said[-1], kind="answer", group="answer"))
                s.stats.questions += 1
                if tools and self.answer_task is asyncio.current_task():
                    self.answer_task = None     # tool actions run to completion once started
                for name in tools:
                    if name in ("next", "back", "repeat", "rescan", "reset"):
                        acted = True
                        await self.command(name)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("LLM answer failed: %s", e)
            said.append(self._pick("not_caught", NOT_CAUGHT))
            self.enqueue(Line(said[-1], kind="answer"))
        finally:
            self.thinking = False
            await self._voice()
        # bring them back to the move they're on, unless the answer already did
        nm = s.next_move()
        if not acted and nm and s.phase == "solving":
            short = set(words(phrasing.short_move(nm[0], s.colours))) - {"the"}
            if not short <= set(words(" ".join(said))):
                text = self.full_move_text()
                self.enqueue(Line(self._pick("ready", READY) + text[0].lower() + text[1:], group="instruction"))

    # ================================================================== solved
    async def _summarize(self) -> None:
        s = self.session
        bd = s.stats.breakdown
        if not bd:
            return
        summary, tip = self._template_summary(bd)
        if self.llm:
            try:
                prompt = ("Write a post-solve breakdown for a beginner who just solved a Rubik's cube with "
                          "your coaching. 'summary': one or two short spoken sentences, warm, mention the time "
                          "and something specific. 'tip': one short sentence on what to practise next. "
                          "Plain words, no notation or jargon.\nStats: " + str(
                              {k: v for k, v in bd.items() if k not in ("summary", "tip")}))
                out = await asyncio.wait_for(self.llm.complete_json(
                    SYSTEM_PROMPT, prompt,
                    {"type": "object", "properties": {"summary": {"type": "string"}, "tip": {"type": "string"}},
                     "required": ["summary", "tip"], "additionalProperties": False}, name="breakdown"), 15)
                summary = phrasing.scrub(out.get("summary") or "") or summary
                tip = phrasing.scrub(out.get("tip") or "") or tip
            except Exception as e:
                log.warning("breakdown summary failed: %s", e)
        if s.phase != "solved" or s.stats.breakdown is not bd:
            return                     # started over / rescanned while the LLM wrote it (SM-7)
        bd["summary"], bd["tip"] = summary, tip
        await self.send([])          # snapshot update: snapshot.breakdown is authoritative
        self.enqueue(Line(summary, kind="celebrate"))

    @staticmethod
    def _template_summary(bd: dict) -> tuple[str, str]:
        secs = int(bd.get("total_seconds") or 0)
        t = f"{secs // 60} minutes and {secs % 60} seconds" if secs >= 60 else f"{secs} seconds"
        summary = f"You solved it in {t}, with {bd.get('total_moves', 0)} moves."
        phases = bd.get("phases") or []
        tip = "Next time, try to look ahead for your next piece while you turn."
        if phases:
            slow = max(phases, key=lambda p: p["seconds"])
            summary += f" The {slow['title'].lower()} took the longest."
            if slow["phase"] == "cross":
                tip = "Practise the cross on its own: try planning it before your first turn."
        return summary, tip

    # ================================================================== timers
    async def tick(self) -> None:
        """Called about twice a second by the server (and explicitly by tests)."""
        s = self.session
        now = self.clock.now()
        if not self.active:
            return
        if self.hearing_since is not None and now - self.hearing_since > HEARING_TIMEOUT_S:
            self.hearing_since = None
            await self._voice()
        quiet = not self.busy and self.hearing_since is None and not self.thinking
        camera = self.last_frame_t is not None and now - self.last_frame_t < CAMERA_ACTIVE_S
        if s.phase in ("scanning", "solving") and camera and quiet \
                and now - self.said_at.get("framing", -1e9) > FRAMING_EVERY_S:
            edge = self.framing_hint()
            if edge:
                # the cube is half out of the picture: say that before any other scan / no-cube help
                self.said_at["framing"] = self.said_at["scan_help"] = self.said_at["no_cube"] = now
                self._framing.clear()
                self.enqueue(Line(self._pick("framing:" + edge, FRAMING_LINES[edge]), kind="nudge"))
                return
        if s.phase == "scanning":
            known = sum(ch != "?" for ch in s.scan.partial_state())
            if known != self.stickers_seen:
                self.stickers_seen, self.stickers_changed_t = known, now
            if (camera and quiet and now - self.stickers_changed_t > SCAN_STUCK_S
                    and now - self.said_at.get("scan_help", -1e9) > NAG_EVERY_S):
                self.said_at["scan_help"] = now
                missing = s.scan.missing()
                if known == 0:
                    text = self._pick("scan_help_none", SCAN_HELP_NONE)
                elif missing:
                    text = self._pick("scan_help_missing", SCAN_HELP_MISSING, c=phrasing.colour_name(missing[0]))
                else:
                    text = self._pick("scan_help_almost", SCAN_HELP_ALMOST)
                self.enqueue(Line(text, kind="nudge", group="scan"))
            return
        if s.phase != "solving":
            return
        nm = s.next_move()
        if s.solution is not self._plan_ref:      # a new plan (rescan, replan): never reuse id()
            self._plan_ref, self._plan_no = s.solution, self._plan_no + 1
        key = (s.pos, tuple(s.undo), self._plan_no)
        if key != self.move_key:
            self.move_key, self.move_key_t = key, now
        if not quiet:
            return
        # (c) no cube in view while solving
        if self.vision_enabled and self.last_frame_t is not None and now - self.said_at.get("no_cube", -1e9) > NAG_EVERY_S:
            no_frames = now - self.last_frame_t > NO_CUBE_S
            no_cube = camera and now - (self.last_obs_t if self.last_obs_t is not None else self.created_t) > NO_CUBE_S
            if no_cube or (no_frames and self._camera_nags < CAMERA_NAGS):
                self.said_at["no_cube"] = now
                if not no_cube:
                    self._camera_nags += 1      # the phone stopped streaming: ask twice, not forever
                self.enqueue(Line(self._pick("no_cube", NO_CUBE) if no_cube else self._pick("no_camera", NO_CAMERA),
                                  kind="nudge"))
                return
        # (d) idle on the same move: say it once more, then stay quiet
        if nm and now - self.move_key_t > IDLE_RESAY_S and self.resaid_key != key:
            self.resaid_key = key
            # the user may be stuck: the clearest form, with what clockwise means
            explain = not nm[0].endswith("2") and nm[1] == "plan"
            self.enqueue(Line(self._pick("take_time", TAKE_TIME) + " " + self.full_move_text(explain),
                              kind="nudge", group="instruction"))

    # ================================================================== misc
    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def close(self):
        for t in list(self.tasks) + ([self._worker] if self._worker else []):
            t.cancel()
