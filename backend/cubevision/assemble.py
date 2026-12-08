"""Build a full cube state from per-face observations coming out of the vision model.

The vision model only has to report, for each cube face it can see in a frame,
the 3x3 sticker colours *as they appear in the image* (row 0 = top of image).
It does NOT need to know which way the face is rotated: we figure that out by
(a) an optional hint — which neighbouring face is visible above it in the image —
and (b) trying the rotations and keeping only combinations where every corner
and edge is a real piece.

Observation JSON accepted by `FaceObservation.from_dict`:

    {"grid": [["W","W","R"],["G","W","W"],["B","O","W"]],   # required (or "stickers")
     "up": "G",                       # optional: centre colour of the face above it in the image
     "neighbors": {"top": "G", "right": "R", "bottom": None, "left": None},  # optional, generalises "up"
     "confidence": [[0.9, ...], ...],  # optional, same shape as grid
     "probs": [[[pW, pY, pR, pO, pG, pB], ...], ...]}  # optional, per-sticker colour probabilities
                                       # (W Y R O G B order) scaled by visibility; null = unreadable

or the sticker-list form:

    {"center": "W",
     "stickers": [{"row": 0, "col": 0, "color": "W", "conf": 0.93}, ...],
     "up": "G"}

How the scan is decided (ScanBuffer):

* Every observation is kept (the last `max_obs` per face, so old views age out) as a
  per-sticker colour distribution plus weights. "probs" from the model are used as is;
  a plain grid becomes a soft one-hot (`hard_p`), weighted by "confidence".
* Observations whose rotation into the cube net is known (a neighbour face was seen in the
  same frame) are averaged in the net frame; leave-one-out checks drop the ones whose
  rotation hint disagrees with everyone else. Views without a hint are aligned to that
  average by likelihood (or to each other while a face has no anchored view at all).
* The cube is read as the most likely *legal* cube given the averaged per-sticker
  distributions (cubefit.fit: every piece once, twist/flip/parity), not as the per-sticker
  majority, so a misread sticker is corrected by the others.
* It is only accepted when that cube beats every nearby legal alternative by a clear
  log-likelihood margin, every face has been seen enough, and (for model observations)
  the answer stayed the same for a few frames (`step()`).
* What the web cube shows while scanning (`partial_state()`) is the same kind of fit over what
  has been seen so far (unseen stickers flat), shown only on stickers that were read, so it is
  always part of a legal cube; `vote_state()` is the raw per-sticker majority.
"""
from __future__ import annotations

import itertools
import logging
from collections import Counter, deque
from dataclasses import dataclass, field, replace

import numpy as np

from .cube import FACES, NORMALS, FACE_OF_NORMAL, STICKERS
from .cubefit import Fit, fit as fit_cube
from .pieces import CORNER_FACES, CORNER_STICKERS, EDGE_FACES, EDGE_STICKERS, validate

log = logging.getLogger("cubevision.scan")
Grid = list[list[str]]
UNKNOWN = "?"
PROB_COLOURS = "WYROGB"       # column order of FaceObservation.probs


def rot_cw(g: Grid) -> Grid:
    return [[g[2 - c][r] for c in range(3)] for r in range(3)]


def rotate(g: Grid, k: int) -> Grid:
    for _ in range(k % 4):
        g = rot_cw(g)
    return g


def _rot_perm(k: int) -> np.ndarray:
    idx = [[r * 3 + c for c in range(3)] for r in range(3)]
    return np.array([i for row in rotate(idx, k) for i in row])


ROT = np.stack([_rot_perm(k) for k in range(4)])      # rotate(grid, k) flat == flat[ROT[k]]
OUTER = np.array([0, 1, 2, 3, 5, 6, 7, 8])


@dataclass
class FaceObservation:
    grid: Grid
    up: str | None = None
    confidence: list[list[float]] | None = None
    neighbors: dict[str, str | None] | None = None   # image edge -> centre colour across it
    probs: list | None = None                         # 3x3 of 6 floats (PROB_COLOURS) or None

    @property
    def center(self) -> str:
        return self.grid[1][1]

    @classmethod
    def from_dict(cls, d: dict) -> "FaceObservation":
        if "grid" in d:
            grid = [[(c or UNKNOWN).upper() for c in row] for row in d["grid"]]
            conf = d.get("confidence")
        else:
            grid = [[UNKNOWN] * 3 for _ in range(3)]
            conf = [[1.0] * 3 for _ in range(3)]
            for s in d["stickers"]:
                grid[s["row"]][s["col"]] = (s.get("color") or UNKNOWN).upper()
                conf[s["row"]][s["col"]] = float(s.get("conf", 1.0))
            if d.get("center"):
                grid[1][1] = d["center"].upper()
        if len(grid) != 3 or any(len(r) != 3 for r in grid):
            raise ValueError("grid must be 3x3")
        if grid[1][1] == UNKNOWN:
            raise ValueError("centre sticker colour is required to identify the face")
        nb = d.get("neighbors") or None
        if nb:
            nb = {k: (v.upper() if v else None) for k, v in nb.items() if k in EDGE_KEYS}
        probs = d.get("probs")
        if probs is not None:
            if len(probs) != 3 or any(len(r) != 3 for r in probs) or any(
                    p is not None and len(p) != 6 for r in probs for p in r):
                raise ValueError("probs must be 3x3 lists of 6 colour probabilities (or null)")
        return cls(grid=grid, up=(d.get("up") or None) and d["up"].upper(), confidence=conf, neighbors=nb,
                   probs=probs)


# direction (0=top,1=right,2=bottom,3=left of the canonical net grid) -> neighbour face
def _neighbours(face: str) -> list[str]:
    out = []
    n = NORMALS[face]
    for r, c in ((0, 1), (1, 2), (2, 1), (1, 0)):
        p, _ = STICKERS[FACES.index(face) * 9 + r * 3 + c]
        d = tuple(p[k] - n[k] for k in range(3))
        out.append(FACE_OF_NORMAL[d])
    return out


NEIGHBOURS = {f: _neighbours(f) for f in FACES}
EDGE_KEYS = ("top", "right", "bottom", "left")


@dataclass
class ScanConfig:
    max_obs: int = 40              # views kept per face (older ones age out)
    floor: float = 0.3             # each view's colour probs are mixed with this much uniform, which
                                   # bounds how much one (possibly wrong) view can say
    temper: float = 1.0            # scale of the summed per-view log-likelihoods
    evidence_cap: float = 6.0      # a sticker counts as at most this many views (consecutive frames are
                                   # strongly correlated, so 30 frames of the same view aren't 30 reads)
    max_disagree: int = 1          # stickers where the accepted cube may overrule the per-sticker majority
    hard_p: float = 0.9            # probability given to a plain grid colour
    known_weight: float = 0.4      # sticker weight needed to show it as read
    margin_hard: float = 6.0       # log-lik margin to accept, plain grids only
    margin_soft: float = 12.0      # log-lik margin to accept when model probabilities are involved
    stable_soft: int = 3           # same answer this many frames in a row (model observations)
    # Second way in, for when a few stickers keep being misread (one colour read as its neighbour,
    # a face boundary placed a little off): the same legal cube wins by a wide margin for a
    # sustained run of frames, even though it overrules more than max_disagree stickers.
    margin_strong: float = 15.0    # log-lik margin for that
    max_disagree_strong: int = 10  # stickers it may overrule
    stable_strong: int = 6         # consecutive frames it must hold (same cube, margin and limit met)
    min_obs_soft: int = 2          # model views of every face before accepting
    rot_drop: float = 2.0          # leave-one-out log-lik by which another rotation must win to drop a view
    align_margin: float = 1.0      # log-lik margin to align a view without a rotation hint
    max_free_faces: int = 6        # faces without any rotation hint the search may enumerate


DEFAULT_SCAN_CONFIG = ScanConfig()     # what new ScanBuffers use (scripts/scan_eval.py --scan tunes it)


@dataclass
class _Obs:
    P: np.ndarray                  # (9, 6) colour distribution per sticker, columns = scheme colours in FACES order
    W: np.ndarray                  # (9,) weight (0 = not seen); centre is always 0
    k: int | None                  # rotation into the net: net = rotate(image, k)
    soft: bool


@dataclass
class _FaceModel:
    A: np.ndarray                  # (9, 6) summed per-view colour log-likelihoods, face frame
    W: np.ndarray                  # (9,) weights
    anchored: bool                 # face frame == net frame (else: frame of a reference view)
    n: int                         # views used
    n_soft: int
    n_dropped: int = 0

    def logq(self, temper: float = 1.0, cap: float | None = None) -> np.ndarray:
        a = self.A * temper
        if cap is not None:
            a = a * (np.minimum(self.W, cap) / np.maximum(self.W, 1e-9))[:, None]
        a = a - a.max(1, keepdims=True)
        return a - np.log(np.exp(a).sum(1, keepdims=True))

    def q(self, temper: float = 1.0) -> np.ndarray:
        return np.exp(self.logq(temper))


class FaceVotes:
    """Read-only view of one face (kept for callers of the old vote-based buffer)."""

    def __init__(self, buf: "ScanBuffer", colour: str):
        self.buf, self.colour = buf, colour

    @property
    def n(self) -> int:
        return len(self.buf.obs.get(self.colour, ()))

    def consensus(self) -> Grid:
        m = self.buf._model(self.colour)
        if m is None:
            return [[UNKNOWN] * 3 for _ in range(3)]
        return self.buf._grid_of(self.colour, m)

    @property
    def abs_rot_votes(self) -> Counter:
        m = self.buf._model(self.colour)
        return Counter({0: m.n}) if m is not None and m.anchored else Counter()


@dataclass
class AssemblyResult:
    ok: bool
    state: str | None = None          # colour facelets in the scheme's reference orientation
    errors: list[str] = field(default_factory=list)
    missing_faces: list[str] = field(default_factory=list)  # centre colours not yet seen
    incomplete: bool = False          # every face seen, but not enough evidence yet
    ambiguous: bool = False
    margin: float = 0.0               # log-lik margin of `state` over the best other legal cube
    enough_views: bool = True         # every face has the minimum number of model views
    disagree: int = 0                 # stickers where `state` differs from the per-sticker majority


class ScanBuffer:
    """Accumulates face observations across frames (the cube must not be turned while scanning)."""

    def __init__(self, scheme: dict[str, str], cfg: ScanConfig | None = None):
        self.scheme = dict(scheme)            # face letter -> centre colour (reference orientation)
        self.face_of_colour = {c: f for f, c in scheme.items()}
        self.cols = [self.scheme[f] for f in FACES]          # column order of the distributions
        self.cfg = cfg or replace(DEFAULT_SCAN_CONFIG)
        self.obs: dict[str, deque[_Obs]] = {}
        self._cache: dict[str, _FaceModel | None] = {}
        self._fit_cache = None
        self._display = None                  # (face models it was computed from, partial_state)
        self._display_cube = None             # (legal cube letters, free-face rotations) shown last
        self.stable_state: str | None = None
        self.stable_n = 0
        self._strong_state: str | None = None    # see ScanConfig.margin_strong
        self._strong_n = 0

    # ------------------------------------------------------------------ public API
    @property
    def faces(self) -> dict[str, FaceVotes]:
        return {c: FaceVotes(self, c) for c in self.obs if self.obs[c]}

    def reset(self):
        self.obs.clear()
        self._cache.clear()
        self._fit_cache = None
        self._display = self._display_cube = None
        self.stable_state, self.stable_n = None, 0
        self._strong_state, self._strong_n = None, 0

    def seen(self) -> list[str]:
        return [c for c in self.obs if self.obs[c]]

    def missing(self) -> list[str]:
        return [self.scheme[f] for f in FACES if self.scheme[f] not in self.seen()]

    def add(self, obs: FaceObservation) -> None:
        col = obs.center
        if col not in self.face_of_colour:
            raise ValueError(f"Unknown centre colour {col!r}; colour scheme is {self.scheme}")
        P, W, soft = self._distribution(obs)
        if W.sum() <= 0:
            return
        o = _Obs(P, W, self._k_abs(obs), soft)
        self.obs.setdefault(col, deque(maxlen=self.cfg.max_obs)).append(o)
        self._cache.pop(col, None)
        self._fit_cache = None

    def partial_state(self) -> str:
        """What to show while scanning: '?' where nothing has been read yet, and elsewhere the
        colour of the most likely *legal* cube given everything seen so far.

        Unseen stickers and faces have a flat likelihood, so the fit (cubefit.fit: every
        piece once, twist, flip and permutation parity, fixed centres of the colour scheme)
        fills them however it likes, but only stickers that have been read (`known_weight`)
        are shown. So the shown arrangement can always be completed to a real cube, and a
        sticker the per-sticker vote reads as an impossible colour shows the legal one.
        Cached per set of face models (i.e. it is refitted only after `add()`); falls back to
        the per-sticker vote (`vote_state`) if anything goes wrong. Never raises.
        """
        try:
            key = tuple(self._model(self.scheme[f]) for f in FACES)
            if self._display is not None and all(a is b for a, b in zip(self._display[0], key)):
                return self._display[1]
            s = self._legal_display(dict(zip(FACES, key)))
            self._display = (key, s)
            return s
        except Exception:
            log.exception("scan: legal display fit failed; showing the per-sticker vote")
            self._display = None
            return self.vote_state()

    # The displayed legal cube only changes when a new one is more likely than the one shown
    # by more than this (log-likelihood, nats; one confident view of a sticker is worth ~2.7),
    # so two nearly tied legal cubes don't make the web cube flicker between them every frame.
    DISPLAY_HOLD = 1.0

    def _legal_display(self, models: dict) -> str:
        cfg = self.cfg
        seen = [f for f in FACES if models[f] is not None]
        if not seen:
            self._display_cube = None
            return UNKNOWN * 54
        logq = {f: models[f].logq(cfg.temper, cfg.evidence_cap) for f in seen}

        def L_for(rots: dict[str, int]) -> np.ndarray:        # as in _assemble; unseen faces flat
            L = np.zeros((54, 6))
            for fi, f in enumerate(FACES):
                if f in logq:
                    k = rots.get(f, 0)
                    L[fi * 9:fi * 9 + 9] = logq[f][ROT[k]] if k else logq[f]
                    L[fi * 9 + 4] = 0.0
            return L

        prev = self._display_cube                     # (face letters, rotations) shown last time
        # faces without a rotation hint: keep last time's rotation, then try the others one face
        # at a time (an exact search over every combination is what _assemble does; this is
        # cheaper and only matters before two faces have been seen together)
        free = [f for f in seen if not models[f].anchored]
        rots = {f: (prev[1].get(f, 0) if prev else 0) for f in free}
        res = self._fit_cache
        if len(seen) == 6 and not free and res is not None and res.state is not None:
            # this frame's assemble() already fitted exactly this likelihood (no free faces,
            # so its only rotation candidate is the net frame): reuse its cube
            letters = "".join(self.face_of_colour[c] for c in res.state)
            fidx = np.array([FACES.index(ch) for ch in letters])
            best = Fit(letters, float(L_for({})[np.arange(54), fidx].sum()), 0.0, [], [], [], [])
        else:
            best = fit_cube(L_for(rots), with_margin=False)
        if len(seen) > 1:
            for f in free:
                for k in range(4):
                    if k == rots[f]:
                        continue
                    r2 = {**rots, f: k}
                    fr = fit_cube(L_for(r2), with_margin=False)
                    if fr.loglik > best.loglik + 1e-9:
                        best, rots = fr, r2
        letters = best.state
        if prev is not None and prev[0] != letters:
            prev_rots = {f: prev[1].get(f, 0) for f in free}
            fidx = np.array([FACES.index(ch) for ch in prev[0]])
            ll_prev = float(L_for(prev_rots)[np.arange(54), fidx].sum())
            if ll_prev >= best.loglik - self.DISPLAY_HOLD:
                letters, rots = prev[0], prev_rots
        self._display_cube = (letters, dict(rots))
        out = []
        for fi, f in enumerate(FACES):
            if models[f] is None:
                out.append(UNKNOWN * 9)
                continue
            k = rots.get(f, 0)
            W = models[f].W[ROT[k]] if k else models[f].W
            out.append("".join(
                self.scheme[letters[fi * 9 + i]] if (i == 4 or W[i] >= cfg.known_weight) else UNKNOWN
                for i in range(9)))
        return "".join(out)

    def vote_state(self) -> str:
        """Per-sticker majority colour, '?' where nothing has been read yet (no cube rules;
        what the display showed before it was constrained to legal cubes, kept for diagnostics
        and as the fallback).

        Faces are placed by centre colour. A face whose rotation isn't known yet is shown
        as first seen.
        """
        out = []
        for f in FACES:
            col = self.scheme[f]
            m = self._model(col)
            if m is None:
                out.append(UNKNOWN * 9)
                continue
            out.append("".join(ch for row in self._grid_of(col, m) for ch in row))
        return "".join(out)

    def assemble(self) -> AssemblyResult:
        """Most likely legal cube from everything seen so far (no frame-to-frame stability check)."""
        if self._fit_cache is not None:
            return self._fit_cache
        try:
            res = self._assemble()
        except Exception:
            log.exception("scan: assembly failed")
            res = AssemblyResult(ok=False, incomplete=True, errors=["Still reading the cube."])
        self._fit_cache = res
        return res

    def step(self) -> AssemblyResult:
        """Call once per frame: `assemble()` plus the stability rule for model observations."""
        res = self.assemble()
        if res.state is None or (not res.ok and not res.incomplete and res.margin <= 0):
            self.stable_state, self.stable_n = None, 0
        elif res.state == self.stable_state:
            self.stable_n += 1
        else:
            self.stable_state, self.stable_n = res.state, 1
        if res.ok and self._any_soft() and self.stable_n < self.cfg.stable_soft:
            return AssemblyResult(ok=False, state=res.state, incomplete=True, margin=res.margin,
                                  errors=["Confirming the scan."], disagree=res.disagree)
        cfg = self.cfg
        strong = (not res.ok and res.state is not None and res.incomplete and res.enough_views
                  and not res.missing_faces and res.margin >= cfg.margin_strong
                  and res.disagree <= cfg.max_disagree_strong and self._any_soft())
        if strong and res.state == self._strong_state:
            self._strong_n += 1
        else:
            self._strong_state, self._strong_n = (res.state, 1) if strong else (None, 0)
        if strong and self._strong_n >= cfg.stable_strong:
            return AssemblyResult(ok=True, state=res.state, margin=res.margin, disagree=res.disagree)
        return res

    # ------------------------------------------------------------------ observations
    def _distribution(self, obs: FaceObservation) -> tuple[np.ndarray, np.ndarray, bool]:
        P = np.full((9, 6), 1 / 6)
        W = np.zeros(9)
        colidx = {c: i for i, c in enumerate(self.cols)}
        if obs.probs is not None:
            order = [PROB_COLOURS.index(c) for c in self.cols]
            for r in range(3):
                for c in range(3):
                    i = r * 3 + c
                    p = obs.probs[r][c]
                    if i == 4 or p is None:
                        continue
                    p = np.clip(np.asarray(p, dtype=np.float64)[order], 0, None)
                    s = p.sum()
                    if s <= 1e-6:
                        continue
                    P[i], W[i] = p / s, min(float(s), 1.0)
            return P, W, True
        for r in range(3):
            for c in range(3):
                i = r * 3 + c
                ch = obs.grid[r][c]
                if i == 4 or ch == UNKNOWN or ch not in colidx:
                    continue
                w = 1.0
                if obs.confidence is not None:
                    try:
                        w = float(obs.confidence[r][c])
                    except (TypeError, ValueError, IndexError):
                        w = 1.0
                if w <= 0:
                    continue
                P[i] = (1 - self.cfg.hard_p) / 5
                P[i, colidx[ch]] = self.cfg.hard_p
                W[i] = min(w, 1.0)
        return P, W, False

    def _k_abs(self, obs: FaceObservation) -> int | None:
        """Rotation of the image grid into the net, from any known neighbour: the face
        across image edge d is canonical neighbour (k_abs + d) % 4."""
        hints = dict(obs.neighbors or {})
        if obs.up and not hints.get("top"):
            hints["top"] = obs.up
        face = self.face_of_colour[obs.center]
        ks = Counter()
        for d, key in enumerate(EDGE_KEYS):
            nb = hints.get(key)
            nb_face = self.face_of_colour.get(nb) if nb else None
            if nb_face in NEIGHBOURS[face]:
                ks[(NEIGHBOURS[face].index(nb_face) - d) % 4] += 1
        if not ks:
            return None
        k, n = ks.most_common(1)[0]
        return k if n == sum(ks.values()) else None        # ignore self-contradicting hints

    def _any_soft(self) -> bool:
        return any(o.soft for dq in self.obs.values() for o in dq)

    # ------------------------------------------------------------------ per-face model
    @staticmethod
    def _fitll(Q: np.ndarray, P: np.ndarray, W: np.ndarray) -> float:
        """log-likelihood of a view (P, W) given per-sticker distributions Q (outer stickers)."""
        return float((W[OUTER] * np.log((Q[OUTER] * P[OUTER]).sum(1) + 1e-9)).sum())

    def _align(self, Q: np.ndarray, o: _Obs) -> int | None:
        """Rotation k (view rotated by k lands in Q's frame) if it is clearly the best."""
        ll = [self._fitll(Q, o.P[ROT[k]], o.W[ROT[k]]) for k in range(4)]
        order = np.argsort(ll)[::-1]
        k1, k2 = int(order[0]), int(order[1])
        if ll[k1] - ll[k2] >= self.cfg.align_margin:
            return k1
        # a symmetric view: the competing rotations say the same thing, either will do
        if np.abs(o.P[ROT[k1]] - o.P[ROT[k2]])[OUTER].max() < 0.2:
            return k1
        return None

    def _ell(self, P: np.ndarray) -> np.ndarray:
        """Bounded per-view log-likelihood of each colour."""
        return np.log((1 - self.cfg.floor) * P + self.cfg.floor / 6)

    def _model(self, col: str) -> _FaceModel | None:
        if col in self._cache:
            return self._cache[col]
        dq = self.obs.get(col)
        try:
            m = self._build_model(list(dq)) if dq else None
        except Exception:                    # never let one odd view break snapshots / the scan
            log.exception("scan: face model for %s failed; ignoring its views for now", col)
            m = None
        self._cache[col] = m
        return m

    def _build_model(self, obs: list[_Obs]) -> _FaceModel:
        temper = self.cfg.temper
        ell = self._ell
        anchored = [o for o in obs if o.k is not None]
        free = [o for o in obs if o.k is None]
        dropped = 0
        if anchored:
            Pn = [o.P[ROT[o.k]] for o in anchored]
            Wn = [o.W[ROT[o.k]] for o in anchored]
            A = sum(ell(p) * w[:, None] for p, w in zip(Pn, Wn))
            Ws = sum(Wn)
            keep = []
            if len(anchored) >= 3:
                # leave-one-out: does each view fit the others best in its hinted rotation?
                P3, W3 = np.stack(Pn), np.stack(Wn)                       # (n, 9, 6), (n, 9)
                Aloo = A[None] - ell(P3) * W3[..., None]
                Aloo = Aloo * temper
                Aloo -= Aloo.max(2, keepdims=True)
                Q = np.exp(Aloo)
                Q /= Q.sum(2, keepdims=True)
                ll = np.stack([(W3[:, ROT[k]][:, OUTER] * np.log(
                    (Q[:, OUTER] * P3[:, ROT[k]][:, OUTER]).sum(2) + 1e-9)).sum(1) for k in range(4)], 1)
                keep = list(ll[:, 1:].max(1) - ll[:, 0] < self.cfg.rot_drop)
            if not any(keep):            # everyone disagrees with everyone: keep them all
                keep = [True] * len(anchored)
            dropped = keep.count(False)
            A = sum((ell(p) * w[:, None] for p, w, k in zip(Pn, Wn, keep) if k), np.zeros((9, 6)))
            Ws = sum((w for w, k in zip(Wn, keep) if k), np.zeros(9))
            n = sum(keep)
            n_soft = sum(1 for o, k in zip(anchored, keep) if k and o.soft)
            is_anchored = n > 0
        else:
            A, Ws, n, n_soft, is_anchored = np.zeros((9, 6)), np.zeros(9), 0, 0, False
        if not is_anchored:
            # no rotation hints: work in the frame of the most informative view
            ref = max(free, key=lambda o: o.W.sum())
            A, Ws, n, n_soft = ell(ref.P) * ref.W[:, None], ref.W.copy(), 1, int(ref.soft)
            rest = [o for o in free if o is not ref]
        else:
            rest = free
        if rest:
            base_A, base_W = A.copy(), Ws.copy()
            for _ in range(2 if not is_anchored else 1):
                Q = _FaceModel(A, Ws, True, 0, 0).q(temper)
                A, Ws = base_A.copy(), base_W.copy()
                nn, ns = n, n_soft
                for o in rest:
                    k = self._align(Q, o)
                    if k is None:
                        continue
                    A += ell(o.P[ROT[k]]) * o.W[ROT[k]][:, None]
                    Ws += o.W[ROT[k]]
                    nn += 1
                    ns += o.soft
            n, n_soft = nn, ns
        return _FaceModel(A, Ws, is_anchored, n, n_soft, dropped)

    def _grid_of(self, col: str, m: _FaceModel) -> Grid:
        Q = m.q(self.cfg.temper)
        g = [[UNKNOWN] * 3 for _ in range(3)]
        for i in range(9):
            if i == 4:
                g[1][1] = col
            elif m.W[i] >= self.cfg.known_weight:
                g[i // 3][i % 3] = self.cols[int(np.argmax(Q[i]))]
        return g

    # ------------------------------------------------------------------ assembly
    def _assemble(self) -> AssemblyResult:
        missing = self.missing()
        if missing:
            return AssemblyResult(ok=False, missing_faces=missing,
                                  errors=[f"Haven't seen the {', '.join(missing)} face(s) yet."])
        cfg = self.cfg
        models = {f: self._model(self.scheme[f]) for f in FACES}
        logq = {f: models[f].logq(cfg.temper, cfg.evidence_cap) for f in FACES}
        free = [f for f in FACES if not models[f].anchored]
        if len(free) > cfg.max_free_faces:
            return AssemblyResult(ok=False, incomplete=True, errors=["Need to see faces together to place them."])

        def L_for(rots: dict[str, int]) -> np.ndarray:
            L = np.zeros((54, 6))
            for fi, f in enumerate(FACES):
                lq = logq[f]
                if rots.get(f):
                    lq = lq[ROT[rots[f]]]
                L[fi * 9:fi * 9 + 9] = lq
                L[fi * 9 + 4] = 0.0
            return L

        combos = self._rotation_candidates(models, free)
        fits = []
        for rots in combos:
            fr = fit_cube(L_for(rots))
            fits.append((fr.loglik, fr, rots))
        fits.sort(key=lambda x: -x[0])
        best_ll, best, rots = fits[0]
        margin = best.margin
        for ll, fr, _ in fits[1:]:
            if fr.state != best.state:
                margin = min(margin, best_ll - ll)
                break
        state = "".join(self.scheme[ch] for ch in best.state)
        # where the legal cube overrides the per-sticker majority
        disagree = 0
        for fi, f in enumerate(FACES):
            q = models[f].q(cfg.temper)
            if rots.get(f):
                q = q[ROT[rots[f]]]
            Wf = models[f].W[ROT[rots[f]]] if rots.get(f) else models[f].W
            for i in range(9):
                if i != 4 and Wf[i] >= cfg.known_weight and self.cols[int(np.argmax(q[i]))] != state[fi * 9 + i]:
                    disagree += 1
        soft = self._any_soft()
        need = cfg.margin_soft if soft else cfg.margin_hard
        few = [self.scheme[f] for f in FACES if soft and models[f].n_soft < cfg.min_obs_soft]
        ambiguous = any(fr.state != best.state and best_ll - ll < need for ll, fr, r in fits[1:] if r != rots)
        if margin >= need and not few and (not soft or disagree <= cfg.max_disagree):
            return AssemblyResult(ok=True, state=state, margin=margin, disagree=disagree)
        if ambiguous:
            return AssemblyResult(ok=False, ambiguous=True, state=state, margin=margin, disagree=disagree,
                                  errors=["Several face rotations fit; show two faces at once so I can tell "
                                          "how they connect."])
        return AssemblyResult(ok=False, incomplete=True, state=state, margin=margin, disagree=disagree,
                              errors=["Not sure about every sticker yet."], enough_views=not few)

    def _rotation_candidates(self, models: dict, free: list[str]) -> list[dict[str, int]]:
        """Rotation choices to try for faces without any rotation hint."""
        if not free:
            return [{}]
        if len(free) <= 2:
            return [dict(zip(free, ks)) for ks in itertools.product(range(4), repeat=len(free))]
        grids = {f: self._grid_of(self.scheme[f], models[f]) for f in FACES}
        options = {f: ([0, 1, 2, 3] if f in free else [0]) for f in FACES}
        combos = _search_rotations(grids, options, self.face_of_colour, need_valid=False, limit=16)
        if combos:
            return [{f: c[f] for f in free} for c in combos]
        if len(free) <= 3:
            return [dict(zip(free, ks)) for ks in itertools.product(range(4), repeat=len(free))]
        # nothing legal under the majority colours: fall back to the hinted frames as they are
        return [{}]


def _agree(a: Grid, b: Grid) -> int:
    return sum(a[r][c] == b[r][c] for r in range(3) for c in range(3) if b[r][c] != UNKNOWN)


def _build(placed: dict[str, Grid]) -> str:
    s = []
    for f in FACES:
        g = placed.get(f)
        for r in range(3):
            for c in range(3):
                s.append(g[r][c] if g else UNKNOWN)
    return "".join(s)


def _search_rotations(grids, options, face_of_colour, need_valid: bool = True, limit: int = 5) -> list:
    """Backtracking over face rotations with piece-legality pruning. Returns the legal
    states (need_valid) or the rotation choices {face: k} whose pieces are all legal."""
    corner_sets = {frozenset(fs): fs for fs in CORNER_FACES}
    edge_sets = {frozenset(fs) for fs in EDGE_FACES}
    order = sorted(FACES, key=lambda f: len(options[f]))
    results: list = []
    placed: dict[str, Grid] = {}
    chosen: dict[str, int] = {}

    def pieces_ok() -> bool:
        st = _build(placed)
        fs = [face_of_colour.get(ch, UNKNOWN) for ch in st]
        seen_c, seen_e = set(), set()
        for sts in CORNER_STICKERS:
            faces = [fs[i] for i in sts]
            if UNKNOWN in faces:
                continue
            key = frozenset(faces)
            if key not in corner_sets or key in seen_c:
                return False
            k = next(i for i, f in enumerate(faces) if f in "UD")
            if tuple(faces[k:] + faces[:k]) != corner_sets[key]:
                return False
            seen_c.add(key)
        for sts in EDGE_STICKERS:
            faces = [fs[i] for i in sts]
            if UNKNOWN in faces:
                continue
            key = frozenset(faces)
            if key not in edge_sets or key in seen_e:
                return False
            seen_e.add(key)
        return True

    def rec(i):
        if len(results) >= limit:
            return
        if i == len(order):
            if need_valid:
                st = _build(placed)
                if validate(st).ok:
                    results.append(st)
            else:
                results.append(dict(chosen))
            return
        f = order[i]
        tried = set()
        for k in options[f]:
            g = rotate(grids[f], k)
            key = str(g)
            if key in tried:      # symmetric face: rotations look identical
                continue
            tried.add(key)
            placed[f] = g
            chosen[f] = k
            if pieces_ok():
                rec(i + 1)
            del placed[f]
            del chosen[f]

    rec(0)
    return results


# ---------------------------------------------------------------- simulation
def observation_of(state: str, face: str, k_image: int = 0, with_up: bool = False,
                   with_neighbors: bool = False) -> dict:
    """Synthesize what a vision model would report for one face of `state`
    seen rotated k_image quarter-turns (useful for tests and the simulator)."""
    o = FACES.index(face) * 9
    g = [[state[o + r * 3 + c] for c in range(3)] for r in range(3)]
    # inverse rotate: image = canonical rotated counter-clockwise k times
    img = rotate(g, (4 - k_image) % 4)
    d = {"grid": img}
    if with_up:
        up_face = NEIGHBOURS[face][k_image % 4]
        d["up"] = state[FACES.index(up_face) * 9 + 4]
    if with_neighbors:
        d["neighbors"] = {key: state[FACES.index(NEIGHBOURS[face][(k_image + i) % 4]) * 9 + 4]
                          for i, key in enumerate(EDGE_KEYS)}
    return d
