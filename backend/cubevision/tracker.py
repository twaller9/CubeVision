"""Live coaching session: scanning -> solving (move tracking) -> solved.

Pure cube logic, no I/O and no timers: feed it the face observations from each frame
(or user commands) and it returns protocol events (see PROTOCOL.md). The only text it
produces is `move.say` (the instruction for the move to show); everything else that is
spoken is decided by the coach (coach.py).

Solving is one move at a time: `snapshot()["next"]` is the move to do now. It is either a
move of the plan (kind "plan") or, after the user made a wrong turn, a move that undoes it
(kind "undo"); the plan resumes once the cube is back on track.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .assemble import EDGE_KEYS, NEIGHBOURS, PROB_COLOURS, FaceObservation, ScanBuffer, rotate
from .cube import FACES, FACE_TURNS, OPPOSITE, apply, centers, invert, simplify
from .pieces import CORNER_NAMES, CORNER_STICKERS, EDGE_NAMES, EDGE_STICKERS
from .solver.cfop import DEFAULT_SCHEME, Solution, solve
from . import phrasing

MATCH_TOLERANCE = 1      # stickers allowed to disagree (vision noise), face_matches()
# --- soft tracking (Session._on_track). Scores are log-likelihoods ("nats"); one sticker read
# confidently as the colour a cube predicts, rather than another colour, is worth about 2.4.
VIEW_FLOOR = 0.3         # each view's colour probabilities are mixed with this much uniform
RO_MIX = 0.2             # red and orange are a small hue step apart and swap with the light (a side in
                         # shadow reads red where it is orange): this share of each one's probability goes
                         # to the other, so a red/orange disagreement is weak evidence, any other strong
FLIP_PENALTY = 0.75      # vision names the sides of a frame together, so one centre read red for orange
                         # (or the reverse) names the whole frame as the cube turned half way round: two
                         # sides are called by their opposites and the third is turned 180 degrees. Every
                         # frame may be read that way round, at this cost
ROT_PENALTY = 5.0        # cost of a view fitting only when turned differently than its neighbours say
WINDOW_VIEWS = 16        # face views the scores are summed over (about a second of video)
SWITCH_MARGIN = 9.0      # another cube must beat the believed one by this much over the window
WRONG_EXTRA = 3.0        # ...and by this much more when it means "the user made a wrong turn"
SUPPORT_NATS = 1.5       # a view "supports" the other cube when it prefers it by this much (two
                         # stickers that differ only as red/orange are worth about 1.8)
SUPPORT_VIEWS = 3        # views that must support it (one more for a wrong turn)
FINISH_VIEWS = 5         # views (of at least two different sides) before the last move counts as done
AMBIGUOUS_NATS = 3.0     # the best alternative must beat the next one by this, else wait
ADVANCE_PRIOR = 0.5      # cost of the next plan move assumed done
ADVANCE_PRIOR_MORE = 2.0 # ...and of every further one (several moves between two looks is unusual),
ADVANCE_PRIOR_CAP = 4    # ...up to this many: beyond that it is "they ran ahead", however far
SKIP_MOVES = 5           # a jump of at least this many moves at once needs stronger proof:
SKIP_MARGIN = 14.0       # ...a wider margin,
SKIP_VIEWS = 6           # ...more supporting views,
SKIP_FACES = 2           # ...of at least this many different sides
LONG_VIEWS = 64          # ...judged over this many views (about four seconds), not just the last second.
SKIP_ONE_FACE_VIEWS = 24 # Or, when only one side is being shown: this many views of it supporting the jump,
SKIP_ONE_FACE_MARGIN = 30.0   # ...by this margin in total,
SKIP_MAX_AGAINST = 2     # ...with at most this many views anywhere that prefer the old cube
RECENT_VIEWS = 6         # the newest views must fit the new cube in absolute terms, not just better:
RECENT_MAX_BAD = 0.34    # ...at most this share of them may disagree with it,
RECENT_BEHIND = 3.0      # ...and no other cube may explain them better than it by more than this (after
                         # two quick turns the window holds views from before and after, and a cube
                         # that is neither can explain the mixture best)
WRONG_PRIOR = 5.0        # cost per wrong turn assumed
DISAGREE_NATS = 5.0      # a view this much worse than its own best reading disagrees with the cube
WIDE_AFTER = 10          # frames in a row the cube explains badly -> also try three wrong turns
WIDE_EVERY = 4           # ...on every n-th frame (it is the expensive search)
LOST_AFTER = 60          # ...this many -> give up and scan again
# --- scanning again after "lost" (Session._resume_near)
NEAR_RADIUS = ((30, 1), (70, 2), (130, 3))   # (up to this many frames since lost, turns away from the old cube tried)
NEAR_VIEWS = 40          # views kept while re-reading
NEAR_MIN_VIEWS = 8       # views needed before the shortcut may answer
NEAR_MIN_FACES = 4       # ...showing at least this many different sides twice
NEAR_MARGIN = 10.0       # the nearby cube must beat every other nearby cube by this
NEAR_PRIOR = 3.0         # cost per turn away from the old cube
NEAR_MAX_BAD = 0.15      # share of views allowed to disagree with it
NEAR_FACE_BAD = 0.34     # ...and of the views of any one side (a missed turn shows up as one side that never fits)
SCAN_STUCK_SECS = 8.0    # every side seen but no confident read for this long -> scan_error nudge
LOOKAHEAD = 80           # plan moves ahead that are considered: the whole rest of the plan (someone
                         # who knows an algorithm does a whole step, or the rest of the solve, in one go)
MAX_UNDO = 3             # more wrong turns than this: re-plan from where the cube is instead
PHASE_ORDER = ("cross", "f2l", "oll", "pll")   # breakdown rows; the final turn counts as "pll" (Finish)


def _face_grid(state: str, centre: str):
    for i, f in enumerate(FACES):
        if state[i * 9 + 4] == centre:
            return [[state[i * 9 + r * 3 + c] for c in range(3)] for r in range(3)]
    return None


_ROT_IDX = [np.array(rotate([[0, 1, 2], [3, 4, 5], [6, 7, 8]], k)).reshape(-1) for k in range(4)]
_COL_IDX = {c: i for i, c in enumerate(PROB_COLOURS)}
_ROWS = np.arange(9)[None, :]
_OPP_IDX = [FACES.index(OPPOSITE[f]) for f in FACES]
_NB_IDX = [[FACES.index(n) for n in NEIGHBOURS[f]] for f in FACES]
# readings of a frame's side names: as given, or the cube turned half way round one of its three
# axes (the two sides on the axis keep their names, the other four are their opposites)
_FLIPS = [list(range(6))] + [[i if FACES[i] in ax else _OPP_IDX[i] for i in range(6)] for ax in ("UD", "RL", "FB")]
_FLIP_COST = np.array([0.0] + [FLIP_PENALTY] * 3)


class _View:
    """One face view as soft evidence: log-probability of each colour at each sticker."""
    __slots__ = ("centre", "frame", "tables", "best", "hints", "_set_id", "_set_vals")

    def __init__(self, obs: FaceObservation, frame: int):
        self.centre, self.frame = obs.center, frame
        nb = dict(obs.neighbors or {})
        if obs.up and not nb.get("top"):
            nb["top"] = obs.up
        self.hints = [nb.get(key) for key in EDGE_KEYS]                  # centre colour across each image edge
        P = np.full((9, 6), 1 / 6)
        for r in range(3):
            for c in range(3):
                i = r * 3 + c
                pr = obs.probs[r][c] if obs.probs else None
                if pr is not None:
                    p = np.clip(np.asarray(pr, float), 0.0, 1.0)
                    P[i] = p + max(0.0, 1.0 - float(p.sum())) / 6      # unseen share -> no opinion
                elif obs.grid[r][c] in _COL_IDX:
                    P[i] = 0.02
                    P[i][_COL_IDX[obs.grid[r][c]]] = 0.9
        P /= P.sum(1, keepdims=True)
        r, o = P[:, _COL_IDX["R"]].copy(), P[:, _COL_IDX["O"]].copy()
        P[:, _COL_IDX["R"]], P[:, _COL_IDX["O"]] = (1 - RO_MIX) * r + RO_MIX * o, (1 - RO_MIX) * o + RO_MIX * r
        L = np.log((1 - VIEW_FLOOR) * P + VIEW_FLOOR / 6)
        L[4] = 0.0                                                       # the centre only names the face
        self.tables = [L[idx] for idx in _ROT_IDX]                       # the view turned 0..3 quarter turns
        self.best = float(L.max(1).sum())                                # its own most likely reading
        self._set_id, self._set_vals = -1, None

    def _turn(self, f: int, h: int, face_of: dict[str, int]) -> int | None:
        """Quarter turns from the image grid to the net of face `f` (reading the frame's side
        names as `_FLIPS[h]`), from the neighbours vision saw; None when they don't say."""
        ks = set()
        for d, col in enumerate(self.hints):
            g = face_of.get(col) if col else None
            if g is not None and _FLIPS[h][g] in _NB_IDX[f]:
                ks.add((_NB_IDX[f].index(_FLIPS[h][g]) - d) % 4)
        return ks.pop() if len(ks) == 1 else None

    def _face_fit(self, cols: np.ndarray, k: int | None) -> np.ndarray:
        """(n, 9) colour indices of n candidate faces -> (n,) fit of this view to each, at its
        best rotation (any other than `k`, when given, costs ROT_PENALTY)."""
        per = np.array([t[_ROWS, cols].sum(1) for t in self.tables])     # (4 rotations, n)
        free = per.max(0)
        return free if k is None else np.maximum(per[k], free - ROT_PENALTY)

    def fit_set(self, cs: "_CandSet") -> np.ndarray:
        """Fit to every candidate of a set under each reading of the frame, (len(_FLIPS),
        len(cs.states)), without the reading's cost. Cached per set."""
        if self._set_id != cs.serial:
            f0 = cs.face_of.get(self.centre)
            if f0 is None:
                self._set_vals = np.full((len(_FLIPS), len(cs.states)), self.best - 30.0)
            else:
                done: dict = {}
                rows = []
                for h in range(len(_FLIPS)):
                    f = _FLIPS[h][f0]
                    key = (f, self._turn(f, h, cs.face_of))
                    if key not in done:
                        cols, inv = cs.faces[f]
                        done[key] = self._face_fit(cols, key[1])[inv]
                    rows.append(done[key])
                self._set_vals = np.array(rows)
            self._set_id = cs.serial
        return self._set_vals


def _fits(views: list, cs: "_CandSet") -> list:
    """Per view, its fit to every candidate of `cs`. The views of one frame are read the same
    way round (see FLIP_PENALTY): for each candidate the reading that suits the frame best."""
    out = []
    n = np.arange(len(cs.states))
    i = 0
    while i < len(views):
        j = i + 1
        while j < len(views) and views[j].frame == views[i].frame:
            j += 1
        per = [v.fit_set(cs) for v in views[i:j]]
        h = (np.sum(per, axis=0) - _FLIP_COST[:, None]).argmax(0)       # per candidate
        share = _FLIP_COST[h] / (j - i)
        out += [p[h, n] - share for p in per]
        i = j
    return out


class _CandSet:
    """Candidate cubes with their six faces de-duplicated, so a view is scored once per distinct
    face content (a few dozen) instead of once per candidate (hundreds to thousands)."""
    _n = 0

    def __init__(self, states: list[str], priors: list[float], meta: list):
        _CandSet._n += 1
        self.serial = _CandSet._n
        self.states, self.meta = states, meta
        self.prior = np.asarray(priors, float)
        self.face_of = {states[0][i * 9 + 4]: i for i in range(6)}
        self.faces = []
        for f in range(6):
            uniq: dict[str, int] = {}
            inv = np.empty(len(states), int)
            for n, st in enumerate(states):
                g = st[f * 9:f * 9 + 9]
                inv[n] = uniq.setdefault(g, len(uniq))
            cols = np.array([[_COL_IDX.get(ch, 0) for ch in g] for g in uniq])
            self.faces.append((cols, inv))


def _axis(view: _View, cs: _CandSet) -> int:
    """Which pair of opposite sides a view shows (the camera never sees both, and one of them may
    have been named as the other)."""
    f = cs.face_of.get(view.centre, -1)
    return min(f, _OPP_IDX[f]) if f >= 0 else -1


def face_matches(state: str, obs: FaceObservation, tol: int = MATCH_TOLERANCE) -> bool:
    g = _face_grid(state, obs.center)
    if g is None:
        return False
    for k in range(4):
        rg = rotate(obs.grid, k)
        bad = sum(1 for r in range(3) for c in range(3) if rg[r][c] != "?" and rg[r][c] != g[r][c])
        if bad <= tol:
            return True
    return False


# ---------------------------------------------------------------- stickers of a step
def _piece(names, stickers, name):
    return list(stickers[names.index(name)])


_CROSS = [i for e in ("DF", "DR", "DB", "DL") for i in _piece(EDGE_NAMES, EDGE_STICKERS, e)] + [31]
_SLOT_PIECES = {"FR": ("DFR", "FR"), "FL": ("DLF", "FL"), "BL": ("DBL", "BL"), "BR": ("DRB", "BR")}
_U_FACE = list(range(9))
_U_EDGES = [1, 3, 4, 5, 7]
_TOP_LAYER = _U_FACE + [9, 10, 11, 18, 19, 20, 36, 37, 38, 45, 46, 47]
_TOP_CORNERS = [i for c in ("URF", "UFL", "ULB", "UBR") for i in _piece(CORNER_NAMES, CORNER_STICKERS, c)]


def _cross_solved(state: str) -> set[str]:
    """Bottom edges (DF, DR, DB, DL) that are in place, solving frame."""
    out = set()
    for e in ("DF", "DR", "DB", "DL"):
        idx = _piece(EDGE_NAMES, EDGE_STICKERS, e)
        if all(state[i] == state[(i // 9) * 9 + 4] for i in idx):
            out.add(e)
    return out


def step_stickers(step, state: str) -> list[int]:
    """Indices (solving frame) of what `step` just solved, keeping only stickers that are in
    their solved colour position in `state` (a last-layer step before the final turn may leave
    the top row of the sides looking unsolved)."""
    stage = phrasing._stage(step)
    if stage == "cross":
        idx = _CROSS
    elif stage == "f2l":
        cn, en = _SLOT_PIECES.get(step.slot, ("DFR", "FR"))
        idx = _piece(CORNER_NAMES, CORNER_STICKERS, cn) + _piece(EDGE_NAMES, EDGE_STICKERS, en)
    elif stage == "eo":
        idx = _U_EDGES
    elif stage in ("co", "oll"):
        idx = _U_FACE
    elif stage == "cp":
        idx = _U_FACE + [i for i in _TOP_CORNERS if i >= 9]
    elif stage in ("ep", "pll"):
        idx = _TOP_LAYER
    else:
        idx = list(range(54))
    cen = {i: state[(i // 9) * 9 + 4] for i in range(54)}
    return sorted({i for i in idx if state[i] == cen[i]})


@dataclass
class Stats:
    started: float | None = None        # when the first plan was ready
    phases: dict = field(default_factory=dict)   # phase -> {"seconds", "moves"}
    mistakes: int = 0
    rescans: int = 0
    questions: int = 0
    moves: int = 0                      # every turn the user made (plan, wrong and undo)
    step_t0: float | None = None
    step_moves: int = 0
    breakdown: dict | None = None

    def add(self, phase: str, seconds: float, moves: int):
        phase = "pll" if phase == "auf" else phase
        p = self.phases.setdefault(phase, {"seconds": 0.0, "moves": 0})
        p["seconds"] += max(0.0, seconds)
        p["moves"] += moves


@dataclass
class Session:
    scheme: dict = field(default_factory=lambda: dict(DEFAULT_SCHEME))
    cross_color: str = "W"
    level: str = "full"              # "full" | "2look"
    clock: Callable[[], float] = time.monotonic
    phase: str = "scanning"          # scanning | solving | solved
    scan: ScanBuffer = None          # type: ignore
    solution: Solution | None = None
    states: list[str] = field(default_factory=list)       # planned state after k face turns
    step_ends: list[int] = field(default_factory=list)    # cumulative move index at end of each step
    pos: int = 0                     # how many plan moves the user has done
    undo: list[str] = field(default_factory=list)         # moves that take the cube back onto the plan
    cur_step: int = 0
    misses: int = 0
    recent: list[FaceObservation] = field(default_factory=list)   # views since the last explained frame
    history: list[dict] = field(default_factory=list)   # move log: {"move", "kind": plan|undo|wrong, "purpose"}
    stats: Stats = field(default_factory=Stats)
    resuming: bool = False           # scanning again after losing track mid-solve
    solve_reason: str = ""           # why the current plan was made: "" | resume | replan | level
    scanned_state: str | None = None  # last cube read by the scan (scan frame)
    scan_stuck: float | None = None  # since when every side was seen without a confident read
    window: list = field(default_factory=list)   # recent face views as soft evidence (_View)
    long: list = field(default_factory=list)     # a longer history of them, for "the user ran ahead"
    poor_frames: int = 0             # frames in a row the believed cube explains badly
    lost_state: str | None = None    # the cube believed in when track was lost (re-read shortcut)
    _frame_no: int = 0
    _lost_frames: int = 0
    _cand_key: tuple | None = None
    _cands: object = None
    _near_key: tuple | None = None
    _near: object = None
    _last_debug: dict | None = None

    def __post_init__(self):
        self.scan = ScanBuffer(self.scheme)

    # ------------------------------------------------------------ public API
    def reset(self) -> list[dict]:
        self.__init__(scheme=self.scheme, cross_color=self.cross_color, level=self.level, clock=self.clock)
        return [{"type": "reset"}]

    def load_state(self, state: str) -> list[dict]:
        """Skip scanning: start coaching from a known colour state."""
        return self._start_solution(state, "resume" if self.resuming else "")

    def on_frame(self, observations: list[FaceObservation]) -> list[dict]:
        if not observations:
            return []
        if self.phase == "scanning":
            return self._on_scan(observations)
        if self.phase == "solving":
            return self._on_track(observations)
        return []

    @property
    def flat(self) -> list[str]:
        return [m for st in self.solution.steps for m in st.moves] if self.solution else []

    @property
    def colours(self) -> dict[str, str]:
        """face letter -> centre colour, solving frame."""
        return centers(self.solution.start_state) if self.solution else dict(self.scheme)

    def actual_state(self) -> str:
        st = self.states[self.pos]
        return apply(st, invert(self.undo)) if self.undo else st

    def next_move(self) -> tuple[str, str] | None:
        """(move, kind) to do now, or None."""
        if self.phase != "solving" or not self.solution:
            return None
        if self.undo:
            return self.undo[0], "undo"
        flat = self.flat
        return (flat[self.pos], "plan") if self.pos < len(flat) else None

    def move_say(self, pos: int | None = None) -> str:
        """Instruction for the current move (or the plan move at `pos`): the side by its centre
        colour and the direction as seen looking straight at it (phrasing.say_move)."""
        if pos is None:
            nm = self.next_move()
            if nm is None:
                return ""
            if nm[1] == "undo":
                return phrasing.say_move(nm[0], self.colours, True)
            pos = self.pos
        flat = self.flat
        if pos >= len(flat):
            return ""
        i = self._step_of(pos)
        start = self.step_ends[i - 1] if i else 0
        k = pos - start          # same form the coach speaks: full for a step's first move, then the short ones
        return phrasing.say_move(flat[pos], self.colours, first=k == 0, form=k - 1)

    def snapshot(self) -> dict:
        d = {"phase": self.phase, "faces_seen": self.scan.seen(), "missing": self.scan.missing()}
        if self.solution:
            disp = self.actual_state()
            n = len(self.solution.steps)
            cur = min(self.cur_step, n)
            nm = self.next_move()
            d.update(
                display_state=disp, state=disp, stickers_known=54,
                orientation=dict(self.solution.orientation), steps=self.steps_view(),
                step_index=cur, move_index=self.pos, total_moves=self.solution.total_moves,
                next={"move": nm[0], "say": self.move_say(), "kind": nm[1]} if nm else None,
                solution=self.solution.to_dict(),
            )
        else:
            disp = self.scan.partial_state()
            d.update(display_state=disp, stickers_known=sum(ch != "?" for ch in disp), next=None)
        d["breakdown"] = self.stats.breakdown if self.phase == "solved" else None
        return d

    def steps_view(self) -> list[dict]:
        out = []
        for i, st in enumerate(self.solution.steps):
            status = "done" if (i < self.cur_step or self.phase == "solved") else (
                "current" if i == self.cur_step else "todo")
            out.append({"index": i, "phase": st.phase, "title": self.title(i), "moves": list(st.moves),
                        "status": status})
        return out

    def title(self, i: int) -> str:
        st = self.solution.steps[i]
        return phrasing.step_title(st, self.colours, self.pair_no(i))

    def pair_no(self, i: int) -> int:
        st = self.solution.steps[i]
        if st.phase != "f2l":
            return 0
        try:   # the solver numbers pairs counting slots that were already solved
            return int(st.title.split(":")[0].split()[-1])
        except ValueError:
            return 1 + sum(1 for s in self.solution.steps[:i] if s.phase == "f2l")

    # ------------------------------------------------------------ commands
    def cmd_next(self) -> list[dict]:
        """The user says they did the current move."""
        nm = self.next_move()
        if nm is None:
            return []
        return self._advance(1)

    def cmd_back(self) -> list[dict]:
        """Go back one move in the current step (the user undid it, or never did it)."""
        if self.phase != "solving" or self.undo:
            return self.cmd_repeat()
        start = self.step_ends[self.cur_step - 1] if self.cur_step else 0
        if self.pos <= start:
            return self.cmd_repeat()
        m = self.flat[self.pos - 1]
        self.pos -= 1
        if self.history and self.history[-1]["kind"] == "plan" and self.history[-1]["move"] == m:
            self.history.pop()        # the move log (what the LLM is told) forgets the taken-back move
        return [{"type": "progress", "move_index": self.pos, "moves_done": invert([m])}, self._move_event()]

    def cmd_repeat(self) -> list[dict]:
        return [self._move_event()] if self.next_move() else []

    def rescan(self, reason: str = "rescan") -> list[dict]:
        """Go back to scanning, keeping the solve statistics (dropped cube, user asked)."""
        if self.phase == "scanning":
            self.scan.reset()
            return [{"type": "lost", "reason": reason}]
        if self.phase == "solved":
            # a new cube after a finished solve: a fresh breakdown, not one added onto the last (SM-11)
            self.stats, self.history = Stats(), []
        else:
            self.stats.rescans += 1
        if self.phase == "solving" and self.solution and self.stats.step_t0 is not None:
            st = self.solution.steps[min(self.cur_step, len(self.solution.steps) - 1)]
            self.stats.add(st.phase, self.clock() - self.stats.step_t0, self.stats.step_moves)
        self.stats.step_t0, self.stats.step_moves = None, 0
        self.resuming = self.phase == "solving"
        self.lost_state = self.actual_state() if self.resuming and self.solution and self.states else None
        self._lost_frames, self.window, self.long, self.poor_frames = 0, [], [], 0
        self.phase = "scanning"
        self.solution, self.states, self.step_ends, self.pos, self.undo = None, [], [], 0, []
        self.cur_step, self.misses, self.recent = 0, 0, []
        self.scan.reset()
        return [{"type": "lost", "reason": reason}]

    def replan(self, reason: str = "level") -> list[dict]:
        """Re-solve from where the cube is now (e.g. the last-layer method changed)."""
        if self.phase != "solving":
            return []
        return self._start_solution(self.actual_state(), reason)

    # ------------------------------------------------------------ scanning
    def _on_scan(self, observations) -> list[dict]:
        events = []
        if self.resuming and self.lost_state:
            try:
                near = self._resume_near(observations)
            except Exception:                      # the shortcut must never break the scan
                near, self.lost_state = None, None
            if near is not None:
                return near
        for o in observations:
            try:
                self.scan.add(o)
            except ValueError as e:
                events.append({"type": "warning", "message": str(e)})
        res = self.scan.step()
        if res.ok:
            self.scanned_state = res.state
            self.scan_stuck = None
            return events + self.load_state(res.state)
        complete = not res.missing_faces and res.state is not None
        now = self.clock()
        if not complete:
            self.scan_stuck = None
        elif self.scan_stuck is None:
            self.scan_stuck = now
        if complete and (res.ambiguous or res.disagree) and now - self.scan_stuck >= SCAN_STUCK_SECS:
            # every side seen but no answer stands out: ask for a better look (the coach
            # rate-limits what it says); old views age out of the buffer by themselves
            return events + [{"type": "scan_error", "errors": res.errors, "ambiguous": res.ambiguous}]
        return events + [{"type": "scan_progress", "faces_seen": self.scan.seen(), "missing": res.missing_faces,
                          "stickers_known": sum(ch != "?" for ch in self.scan.partial_state())}]

    def _start_solution(self, state: str, reason: str = "") -> list[dict]:
        sol = solve(state, cross_color=self.cross_color, level=self.level)
        if not sol.ok:
            self.scan.reset()
            self.phase = "scanning"
            # no stale plan next to phase=scanning (SM-10)
            self.solution, self.states, self.step_ends, self.pos, self.undo = None, [], [], 0, []
            self.cur_step, self.misses, self.recent = 0, 0, []
            return [{"type": "scan_error", "errors": sol.errors, "ambiguous": False}]
        # (a re-plan mid-step keeps the step timer running into the new plan's step)
        self.solution = sol
        self.states = [sol.start_state]
        self.step_ends = []
        for st in sol.steps:
            for m in st.moves:
                self.states.append(apply(self.states[-1], m))
            self.step_ends.append(len(self.states) - 1)
        self.pos, self.undo, self.cur_step, self.misses, self.recent = 0, [], 0, 0, []
        self.window, self.long, self.poor_frames, self.lost_state, self._cand_key = [], [], 0, None, None
        self.solve_reason = reason
        self.resuming = False
        self.phase = "solving"
        now = self.clock()
        if self.stats.started is None:
            self.stats.started = now
        ev = [{"type": "solution", "orientation": dict(sol.orientation), "steps": self.steps_view(),
               "total_moves": sol.total_moves, "solution": sol.to_dict()}]
        steps = sol.steps
        # steps that need no moves at the start of a resumed plan are skipped silently
        if reason:
            while self.cur_step < len(steps) and not steps[self.cur_step].moves:
                self.cur_step += 1
        if self.cur_step < len(steps) and steps[self.cur_step].moves:
            ev.append(self._step_event(self.cur_step))
            if self.stats.step_t0 is None:
                self.stats.step_t0, self.stats.step_moves = now, 0
        return ev + self._transitions()

    # ------------------------------------------------------------ tracking
    def _step_of(self, pos: int) -> int:
        for i, end in enumerate(self.step_ends):
            if pos < end:
                return i
        return len(self.step_ends)

    def _step_event(self, i: int) -> dict:
        st = self.solution.steps[i]
        return {"type": "step", "index": i, "of": len(self.solution.steps), "phase": st.phase,
                "title": self.title(i)}

    def _move_event(self) -> dict:
        m, kind = self.next_move()
        return {"type": "move", "move": m, "say": self.move_say(), "kind": kind, "move_index": self.pos}

    def _transitions(self, with_move: bool = True) -> list[dict]:
        """Close finished steps, open the next one, then show the next move (or finish)."""
        ev: list[dict] = []
        steps = self.solution.steps
        now = self.clock()
        while self.cur_step < len(steps) and not self.undo and self.pos >= self.step_ends[self.cur_step]:
            i = self.cur_step
            st = steps[i]
            if st.moves and self.stats.step_t0 is not None:
                self.stats.add(st.phase, now - self.stats.step_t0, self.stats.step_moves)
            self.stats.step_t0, self.stats.step_moves = now, 0
            ev.append({"type": "step_done", "index": i, "phase": st.phase, "title": self.title(i),
                       "label": self.title(i), "stickers": step_stickers(st, self.actual_state())})
            self.cur_step += 1
            if self.cur_step < len(steps) and steps[self.cur_step].moves:
                ev.append(self._step_event(self.cur_step))
        if self.cur_step >= len(steps) and not self.undo:
            self.phase = "solved"
            self.stats.breakdown = self._breakdown()
            ev.append({"type": "solved", "breakdown": self.stats.breakdown})
        elif with_move:
            ev.append(self._move_event())
        return ev

    def _breakdown(self) -> dict:
        now = self.clock()
        st = self.stats
        cols = self.colours
        phases = [{"phase": p, "title": phrasing.phase_title(p, cols), "seconds": round(st.phases[p]["seconds"], 1),
                   "moves": st.phases[p]["moves"]} for p in PHASE_ORDER if p in st.phases]
        return {"total_seconds": round(now - (st.started if st.started is not None else now), 1),
                "total_moves": st.moves, "mistakes": st.mistakes, "rescans": st.rescans,
                "questions": st.questions, "phases": phases, "summary": "", "tip": ""}

    def _future(self) -> list[tuple[str, str]]:
        """The moves expected next: pending undo moves, then the plan."""
        flat = self.flat
        fut = [(m, "undo") for m in self.undo]
        fut += [(flat[k], "plan") for k in range(self.pos, min(len(flat), self.pos + LOOKAHEAD))]
        return fut

    def _advance(self, j: int) -> list[dict]:
        """The user did the next `j` expected moves."""
        fut = self._future()[:j]
        if not fut:
            return []
        n_undo = sum(1 for _, k in fut if k == "undo")
        n_plan = len(fut) - n_undo
        self.undo = self.undo[n_undo:]
        start = self.pos
        self.pos += n_plan
        self._count([m for m, _ in fut], [k for _, k in fut], start)
        ev = [{"type": "progress", "move_index": self.pos, "moves_done": [m for m, _ in fut]}]
        return ev + self._transitions()

    def _count(self, moves: list[str], kinds: list[str], plan_start: int | None = None):
        p = plan_start
        for m, k in zip(moves, kinds):
            purpose = ""
            if k == "plan" and p is not None:
                purpose = self.move_purpose(p)
                p += 1
            self.history.append({"move": m, "kind": k, "purpose": purpose})
        self.history = self.history[-50:]
        self.stats.moves += len(moves)
        self.stats.step_moves += len(moves)

    def move_purpose(self, p: int) -> str:
        """What plan move `p` is working towards, in words (for the coach's move log)."""
        if not self.solution or p >= len(self.flat):
            return ""
        i = self._step_of(p)
        st = self.solution.steps[i]
        cols = self.colours
        title = self.title(i)
        if st.phase == "cross":
            end = self.step_ends[i]
            before = _cross_solved(self.states[p])
            final = _cross_solved(self.states[end])
            for j in range(p + 1, end + 1):
                new = (_cross_solved(self.states[j]) - before) & final
                if new:
                    e = sorted(new)[0]
                    side = phrasing.colour_name(cols[e[1]])
                    when = ("this move puts it in place" if j == p + 1 else
                            f"setting it up; it lands in place {j - p - 1} move{'s' if j - p - 1 > 1 else ''} later")
                    return (f"part of the {title.lower()}: bringing the {phrasing.colour_name(cols['D'])} and {side} "
                            f"edge home, under the {side} centre ({when})")
            return f"part of the {title.lower()}"
        if st.phase == "f2l":
            return (f"part of {title.lower()}: pairing the {phrasing.pair_colours(st.slot, cols)} corner and edge "
                    f"and putting them into the {phrasing.slot_words(st.slot, cols)} slot")
        return f"part of the step \"{title}\": {phrasing.step_why(st, cols)}"

    def _on_track(self, observations) -> list[dict]:
        """Soft tracking. Every view is scored against the cube we believe in and against the
        cubes a few turns away from it (the next plan moves, one or two wrong turns, more when
        things look bad), using the colour probabilities; the scores are summed over the last
        few views. The belief only changes when one alternative explains several recent views
        clearly better, so a misread sticker, a face outline that is a little off or a blurred
        frame changes nothing. Vision's names for the sides are evidence too, not fact: a frame
        may be read as the cube turned half way round (FLIP_PENALTY), red and orange count as
        nearly the same colour (RO_MIX), and where vision saw a side's neighbours they say which
        way round the side is (ROT_PENALTY), which is what tells a turn of the side being looked
        at from its opposite. "Lost" (scan again) is the last resort after a long run of views
        that nothing nearby explains."""
        self._frame_no += 1
        recs = [_View(o, self._frame_no) for o in observations]
        self.window = (self.window + recs)[-WINDOW_VIEWS:]
        self.long = (self.long + recs)[-LONG_VIEWS:]
        wide = self.poor_frames >= WIDE_AFTER and self._frame_no % WIDE_EVERY == 0
        cs = self._candidates(wide)                      # index 0 = the cube we believe in
        fits = _fits(self.window, cs)                    # per view, (candidates,)
        total = cs.prior + (np.sum(fits, axis=0) if fits else 0.0)
        gain = total - total[0]
        order = np.argsort(-gain)[:4]
        self._last_debug = {"views": len(self.window), "poor_frames": self.poor_frames, "wide": wide,
                            "top": [(round(float(gain[i]), 1), *cs.meta[i][:1], cs.meta[i][1] if cs.meta[i][0] == "advance"
                                     else cs.meta[i][2]) for i in order if i != 0][:3]}
        b = int(order[0]) if order[0] != 0 else (int(order[1]) if len(order) > 1 else 0)
        if b != 0 and gain[b] >= SWITCH_MARGIN and cs.meta[b][0] == "partial":
            # half way through a half turn: on the way, neither done nor wrong (as long as that
            # really is what the newest views show)
            recent = fits[-RECENT_VIEWS:]
            bad = sum(1 for r, v in zip(self.window[-RECENT_VIEWS:], recent) if r.best - float(v[b]) > DISAGREE_NATS)
            if bad <= RECENT_MAX_BAD * len(recent):
                self.poor_frames = 0
                return []
            b = 0
        if b != 0 and gain[b] >= SWITCH_MARGIN:
            kind, a, wrong = cs.meta[b]
            sup = [r for r, v in zip(self.window, fits) if v[b] - v[0] >= SUPPORT_NATS]
            runner = max((float(gain[i]) for i in order if i not in (0, b)), default=-1e9)
            finishing = kind == "advance" and self.pos + a >= len(self.flat) and not self.undo[a:]
            jump = a if kind == "advance" else a + len(wrong)
            far = jump >= 3                                                  # a big jump needs more
            need_views = FINISH_VIEWS if finishing or far else SUPPORT_VIEWS + (1 if kind == "wrong" else 0)
            need_faces = 2 if finishing or far else 1
            need = SWITCH_MARGIN + (WRONG_EXTRA if kind == "wrong" else 0.0)
            if jump >= SKIP_MOVES:                                           # they ran ahead by themselves
                need, need_views, need_faces = max(need, SKIP_MARGIN), SKIP_VIEWS, SKIP_FACES
            recent = list(zip(self.window, fits))[-RECENT_VIEWS:]
            bad = sum(1 for r, v in recent if r.best - float(v[b]) > DISAGREE_NATS)
            if far:                       # a cube that far away must explain everything in the window
                bad_all = sum(1 for r, v in zip(self.window, fits) if r.best - float(v[b]) > DISAGREE_NATS)
                bad = max(bad, bad_all * len(recent) / len(self.window))
            now = cs.prior + np.sum([v for _, v in recent], axis=0)
            if (gain[b] >= need and len(sup) >= need_views and bad <= RECENT_MAX_BAD * len(recent)
                    and now[b] >= float(now.max()) - RECENT_BEHIND
                    and len({_axis(r, cs) for r in sup}) >= need_faces and gain[b] - runner >= AMBIGUOUS_NATS):
                # keep only the views that fit the new cube at least as well as the old one
                self.window = [r for r, v in zip(self.window, fits) if v[b] >= v[0]]
                self.long = list(self.window)
                self.poor_frames = 0
                self.misses, self.recent = 0, []
                if kind == "advance":
                    return self._advance(a)
                return self._went_wrong(a, wrong)
        skip = self._ran_ahead(cs) if recs else None
        if skip is not None:
            self.window, self.long, self.poor_frames = [], [], 0
            self.misses, self.recent = 0, []
            return self._advance(skip)
        # nothing changed (as far as we can tell). Is the cube we believe in still what we see?
        if recs:
            bad = sum(1 for r, v in zip(recs, fits[-len(recs):]) if r.best - float(v[0]) > DISAGREE_NATS)
            if bad and bad * 2 >= len(recs):
                self.poor_frames += 1
            else:
                self.poor_frames = max(0, self.poor_frames - 2)
        self.misses = self.poor_frames
        if self.poor_frames >= LOST_AFTER:
            return self.rescan("lost")
        return []

    def _ran_ahead(self, cs: "_CandSet") -> int | None:
        """Did the user run far ahead in the plan by themselves (a whole algorithm, the rest of the
        solve)? Then the cube sits still at a later plan position and often only one side is being
        shown, so this is judged over the longer view history: -> plan moves done, or None."""
        idx = [i for i, m in enumerate(cs.meta) if m[0] == "advance" and m[1] >= SKIP_MOVES]
        if not idx or len(self.long) < SKIP_VIEWS:
            return None
        fits = np.array(_fits(self.long, cs))                          # (views, candidates)
        diff = fits[:, idx] - fits[:, [0]]                              # each view: candidate vs believed cube
        gain = diff.sum(0) + cs.prior[idx]
        k = int(np.argmax(gain))
        b, d = idx[k], diff[:, k]
        others = np.delete(gain, k)
        if others.size and gain[k] - float(others.max()) < AMBIGUOUS_NATS:
            return None                                                 # two later positions fit alike: wait
        sup = [r for r, v in zip(self.long, d) if v >= SUPPORT_NATS]
        against = int((d <= -SUPPORT_NATS).sum())
        recent = fits[-RECENT_VIEWS:, b]
        bad = sum(1 for r, v in zip(self.long[-RECENT_VIEWS:], recent) if r.best - float(v) > DISAGREE_NATS)
        if bad > RECENT_MAX_BAD * len(recent):
            return None
        faces = {_axis(r, cs) for r in sup}
        two_sides = gain[k] >= SKIP_MARGIN and len(sup) >= SKIP_VIEWS and len(faces) >= SKIP_FACES
        one_side = (gain[k] >= SKIP_ONE_FACE_MARGIN and len(sup) >= SKIP_ONE_FACE_VIEWS
                    and against <= SKIP_MAX_AGAINST)
        if (two_sides and against <= max(SKIP_MAX_AGAINST, len(sup) // 4)) or one_side:
            return cs.meta[b][1]
        return None

    def _candidates(self, wide: bool) -> _CandSet:
        """The believed cube (index 0) and the cubes near it, each with a log prior and what it
        would mean: ("advance", a, None) = the next `a` expected moves were done; ("wrong", a, b)
        = `a` plan moves were done, then the wrong turns `b`; ("partial", 0, b) = the expected
        half turn is a quarter turn `b` under way."""
        key = (self.pos, tuple(self.undo), id(self.solution), wide)
        if self._cand_key == key:
            return self._cands
        cur = self.actual_state()
        out: dict = {}

        def put(st, prior, kind, a, b):
            if st != cur and (st not in out or out[st][0] < prior):
                out[st] = (prior, kind, a, b)

        fut = self._future()
        if fut and fut[0][0].endswith("2"):              # a half turn is often made as two quarter turns
            for q in (fut[0][0][0], fut[0][0][0] + "'"):
                put(apply(cur, q), -ADVANCE_PRIOR, "partial", 0, [q])
        st = cur
        for j, (m, _) in enumerate(fut[:LOOKAHEAD], 1):
            st = apply(st, m)
            put(st, -ADVANCE_PRIOR - ADVANCE_PRIOR_MORE * (min(j, ADVANCE_PRIOR_CAP) - 1), "advance", j, None)
        flat = self.flat
        bases = [(cur, 0)] if self.undo else [
            (self.states[self.pos + k], k) for k in range(3) if self.pos + k <= len(flat)]
        for base, k in bases:
            for m1 in FACE_TURNS:
                s1 = apply(base, m1)
                put(s1, -WRONG_PRIOR - ADVANCE_PRIOR * k, "wrong", k, [m1])
                for m2 in FACE_TURNS:
                    if m2[0] == m1[0]:
                        continue
                    s2 = apply(s1, m2)
                    put(s2, -2 * WRONG_PRIOR - ADVANCE_PRIOR * k, "wrong", k, [m1, m2])
                    if wide and k == 0:
                        for m3 in FACE_TURNS:
                            if m3[0] != m2[0]:
                                put(apply(s2, m3), -3 * WRONG_PRIOR, "wrong", 0, [m1, m2, m3])
        states = [cur] + list(out)
        self._cand_key = key
        self._cands = _CandSet(states, [0.0] + [out[st][0] for st in out],
                               [("stay", 0, None)] + [out[st][1:] for st in out])
        return self._cands

    def track_debug(self) -> dict:
        """For the diagnostics recorder."""
        nm = self.next_move()
        return {"pos": self.pos, "undo": list(self.undo), "step": self.cur_step, "next": nm and nm[0],
                "state": self.actual_state() if self.solution else None, **(self._last_debug or {})}

    def _resume_near(self, observations) -> list[dict] | None:
        """Scanning again after losing track: the cube is almost certainly the one we had, or a
        turn or two away from it (nobody does twenty wrong turns by accident). So while the full
        scan runs, test the cubes near the last one against what has been seen since: the same
        cube and one turn away at first, then two, then three turns away as time passes without
        an answer. After that only the full scan decides."""
        self._lost_frames += 1
        self.window = (self.window + [_View(o, self._lost_frames) for o in observations])[-NEAR_VIEWS:]
        n = self._lost_frames
        radius = next((r for limit, r in NEAR_RADIUS if n <= limit), None)
        if radius is None:
            self.lost_state = None          # give up on the shortcut; the full scan decides
            return None
        if len(self.window) < NEAR_MIN_VIEWS or n % 3:
            return None
        per_face: dict = {}
        for r in self.window:
            per_face[r.centre] = per_face.get(r.centre, 0) + 1
        if sum(1 for v in per_face.values() if v >= 2) < NEAR_MIN_FACES:
            return None
        cs = self._near_states(self.lost_state, radius)
        fits = _fits(self.window, cs)
        total = cs.prior + np.sum(fits, axis=0)
        order = np.argsort(-total)
        i = int(order[0])
        runner = float(total[order[1]]) if len(order) > 1 else -1e9
        seen: dict = {}
        for r, v in zip(self.window, fits):
            n_bad = seen.setdefault(r.centre, [0, 0])
            n_bad[0] += 1
            n_bad[1] += r.best - float(v[i]) > DISAGREE_NATS
        bad = sum(b for _, b in seen.values())
        if (total[i] - runner < NEAR_MARGIN or bad > NEAR_MAX_BAD * len(self.window)
                or any(b > NEAR_FACE_BAD * n for n, b in seen.values() if n >= 2)):
            return None
        st = cs.states[i]
        self.lost_state = None
        self.scanned_state = st
        return self._start_solution(st, "resume")

    def _near_states(self, base: str, radius: int) -> _CandSet:
        key = (base, radius)
        if self._near_key == key:
            return self._near
        out = {base: 0}
        frontier = [(base, "")]
        for d in range(1, radius + 1):
            nxt = []
            for st, last in frontier:
                for m in FACE_TURNS:
                    if m[0] == last:
                        continue
                    s2 = apply(st, m)
                    if s2 not in out:
                        out[s2] = d
                        nxt.append((s2, m[0]))
            frontier = nxt
        self._near_key = key
        self._near = _CandSet(list(out), [-NEAR_PRIOR * d for d in out.values()], list(out.values()))
        return self._near

    def _went_wrong(self, k: int, wrong: list[str]) -> list[dict]:
        """The user did `k` plan moves and then the turns `wrong`: walk them through undoing it
        (or re-plan from where the cube is when that would be long)."""
        flat = self.flat
        self.misses, self.recent = 0, []
        ev: list[dict] = []
        if not k and not self.undo and len(wrong) == 1 and self.pos > (
                self.step_ends[self.cur_step - 1] if self.cur_step else 0):
            last = flat[self.pos - 1]
            if wrong[0][0] == last[0] and (last.endswith("2") or wrong == invert([last])):
                # the last move of this step taken back (or seen done too early; all or half of
                # a half turn): simply a step back, nothing to undo and no mistake
                return self.cmd_back()
        if k:
            plan = flat[self.pos:self.pos + k]
            self._count(plan, ["plan"] * k, self.pos)
            self.pos += k
            ev.append({"type": "progress", "move_index": self.pos, "moves_done": plan})
            ev += self._transitions(with_move=False)
            if self.phase == "solved":   # finished, then turned something: undo it after all
                self.phase = "solving"
                self.stats.breakdown = None
                ev = [e for e in ev if e["type"] != "solved"]
        self._count(wrong, ["wrong"] * len(wrong))
        self.stats.mistakes += 1
        new_undo = simplify(invert(wrong) + self.undo)
        if len(new_undo) > MAX_UNDO:
            actual = apply(self.states[self.pos], invert(new_undo))
            ev.append({"type": "off_track", "detected_moves": wrong, "undo": []})
            return ev + self._start_solution(actual, "replan")
        self.undo = new_undo
        ev.append({"type": "off_track", "detected_moves": wrong, "undo": list(new_undo)})
        if not self.undo:
            return ev + self._transitions()
        return ev + [self._move_event()]
